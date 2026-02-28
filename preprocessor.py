"""
data/preprocessor.py

Preprocessing pipeline:
  - Loads raw JSONL → tokenizes with a pretrained or custom BPE tokenizer
  - Supports instruction-tuning format AND causal LM format
  - Computes and stores dataset statistics
  - Builds NSL-KDD feature pipeline with sklearn
"""

import os
import json
import logging
import numpy as np
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# TOKENIZATION
# ─────────────────────────────────────────────────────────────

def load_tokenizer(config: dict):
    """
    Load tokenizer. If base_model is set, use its tokenizer.
    Otherwise build a custom BPE tokenizer from training data.
    """
    try:
        from transformers import AutoTokenizer
    except ImportError:
        raise ImportError("Run: pip install transformers")

    base_model = config.get("base_model", "gpt2")
    mode = config.get("mode", "finetune")
    cache_dir = config["paths"]["cache"]

    if mode == "finetune" and base_model != "scratch":
        print(f"  Loading tokenizer: {base_model}")
        tokenizer = AutoTokenizer.from_pretrained(base_model, cache_dir=cache_dir)
        # GPT-2 has no pad token by default — use EOS as pad
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        # Add cybersecurity-specific special tokens
        special_tokens = {
            "additional_special_tokens": [
                "<|cve|>", "<|technique|>", "<|mitigation|>", "<|ioc|>"
            ]
        }
        tokenizer.add_special_tokens(special_tokens)
        print(f"  Tokenizer vocab size: {len(tokenizer):,}")
        return tokenizer
    else:
        return _build_bpe_tokenizer(config)


def _build_bpe_tokenizer(config: dict):
    """
    Train a BPE tokenizer from scratch on the corpus.
    Uses HuggingFace tokenizers library for proper BPE.
    """
    try:
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    except ImportError:
        raise ImportError("Run: pip install tokenizers")

    raw_dir = config["data"]["raw_dir"]
    processed_dir = config["data"]["processed_dir"]
    vocab_size = config["transformer"]["vocab_size"]

    corpus_file = os.path.join(raw_dir, "all_instruction.jsonl")
    if not os.path.exists(corpus_file):
        raise FileNotFoundError(f"Corpus not found: {corpus_file}. Run collection first.")

    # Write training corpus to text file
    corpus_text_path = os.path.join(processed_dir, "corpus.txt")
    os.makedirs(processed_dir, exist_ok=True)

    print("  Building BPE corpus...")
    with open(corpus_file) as fin, open(corpus_text_path, "w") as fout:
        for line in fin:
            item = json.loads(line)
            fout.write(item.get("instruction", "") + "\n")
            fout.write(item.get("output", "") + "\n")

    print(f"  Training BPE tokenizer (vocab_size={vocab_size:,})...")
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    special_tokens = ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>", "<|sep|>",
                      "<|cve|>", "<|technique|>", "<|mitigation|>", "<|ioc|>"]

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special_tokens,
        show_progress=True,
    )
    tokenizer.train([corpus_text_path], trainer)

    save_path = os.path.join(processed_dir, "tokenizer.json")
    tokenizer.save(save_path)
    print(f"  ✓ BPE tokenizer saved → {save_path}")

    return tokenizer


# ─────────────────────────────────────────────────────────────
# DATASET PREPROCESSOR
# ─────────────────────────────────────────────────────────────

class InstructionDatasetPreprocessor:
    """
    Preprocesses instruction-tuning data into tokenized tensors.

    Supports two training objectives:
      - "causal_lm": full sequence prediction (input + output concatenated)
      - "seq2seq": only compute loss on the output (masks the input/instruction)

    We use "causal_lm" with masked instruction tokens by default —
    this trains the model to generate answers given a question prefix
    without "wasting" loss on predicting the question itself.
    """

    INSTRUCTION_TEMPLATE = (
        "### System:\n{system}\n\n"
        "### Question:\n{instruction}\n\n"
        "### Answer:\n{output}"
    )

    def __init__(self, tokenizer, config: dict):
        self.tokenizer = tokenizer
        self.max_input_len = config["data"]["max_input_length"]
        self.max_target_len = config["data"]["max_target_length"]
        self.max_total_len = self.max_input_len + self.max_target_len
        self.system_prompt = SYSTEM_PROMPT

    def encode_sample(self, item: dict) -> Optional[dict]:
        """
        Tokenize one instruction-tuning sample.
        Returns dict with input_ids and labels, or None if too long.

        Labels: -100 for instruction tokens (ignored in loss),
                actual token ids for answer tokens.
        """
        instruction = item.get("instruction", "").strip()
        output = item.get("output", "").strip()

        if not instruction or not output:
            return None

        # Format the prompt prefix (instruction part — no loss)
        prompt = (
            f"### System:\n{self.system_prompt}\n\n"
            f"### Question:\n{instruction}\n\n"
            f"### Answer:\n"
        )
        completion = output + self.tokenizer.eos_token

        # Tokenize separately to know boundary
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        completion_ids = self.tokenizer.encode(completion, add_special_tokens=False)

        # Check total length
        total_len = len(prompt_ids) + len(completion_ids)
        if total_len > self.max_total_len:
            # Truncate completion to fit (prefer keeping full instruction)
            max_completion = self.max_total_len - len(prompt_ids)
            if max_completion < 50:  # Answer too short to be useful
                return None
            completion_ids = completion_ids[:max_completion]

        input_ids = prompt_ids + completion_ids
        # -100 = ignored in CrossEntropyLoss (instruction tokens)
        labels = [-100] * len(prompt_ids) + completion_ids

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": [1] * len(input_ids),
        }

    def process_file(self, jsonl_path: str, output_path: str) -> int:
        """Process a JSONL file and save tokenized samples."""
        samples = []
        skipped = 0

        with open(jsonl_path, encoding="utf-8") as f:
            lines = f.readlines()

        for line in lines:
            try:
                item = json.loads(line.strip())
                encoded = self.encode_sample(item)
                if encoded:
                    samples.append(encoded)
                else:
                    skipped += 1
            except Exception:
                skipped += 1

        if skipped:
            logger.warning(f"Skipped {skipped} samples from {jsonl_path}")

        # Save as numpy arrays with padding
        if samples:
            max_len = max(len(s["input_ids"]) for s in samples)
            pad_id = self.tokenizer.pad_token_id or 0

            input_ids = np.full((len(samples), max_len), pad_id, dtype=np.int32)
            labels = np.full((len(samples), max_len), -100, dtype=np.int32)
            attention_mask = np.zeros((len(samples), max_len), dtype=np.int8)

            for i, s in enumerate(samples):
                l = len(s["input_ids"])
                input_ids[i, :l] = s["input_ids"]
                labels[i, :l] = s["labels"]
                attention_mask[i, :l] = s["attention_mask"]

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            np.savez_compressed(
                output_path,
                input_ids=input_ids,
                labels=labels,
                attention_mask=attention_mask,
            )

        print(f"  ✓ {len(samples):,} samples (skipped {skipped}) → {output_path}.npz")
        return len(samples)


# ─────────────────────────────────────────────────────────────
# NSL-KDD PREPROCESSING
# ─────────────────────────────────────────────────────────────
# Import canonical constants from their single source-of-truth:
#   NSL_KDD_COLUMNS  -> data.collector  (defines the feature schema)
#   CLASS_NAMES      -> models.classifier (defines the output class names)
from data.collector import SYSTEM_PROMPT, NSL_KDD_COLUMNS as NSL_KDD_FEATURE_NAMES
from models.classifier import CLASS_NAMES


def preprocess_nsl_kdd(raw_dir: str, processed_dir: str, config: dict):
    """
    Full NSL-KDD preprocessing pipeline.
    - One-hot encode categorical features
    - StandardScaler normalization
    - Compute class weights for imbalanced data
    - Save train/val/test splits
    """
    try:
        import pandas as pd
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        from sklearn.utils.class_weight import compute_class_weight
        import joblib
    except ImportError:
        raise ImportError("Run: pip install pandas scikit-learn joblib")

    filepath = os.path.join(raw_dir, "nsl_kdd.jsonl")
    if not os.path.exists(filepath):
        logger.error("NSL-KDD data not found. Run data collection first.")
        return

    print("  Loading NSL-KDD data...")
    records = []
    with open(filepath) as f:
        for line in f:
            rec = json.loads(line.strip())
            features = rec["features"]
            label = rec["label"]
            row = {}
            for col in NSL_KDD_FEATURE_NAMES:
                row[col] = features.get(col, "0")
            row["label"] = label
            row["split"] = rec.get("split", "train")
            records.append(row)

    df = pd.DataFrame(records)

    # ── Encode categoricals ───────────────────────────────────
    cat_cols = ["protocol_type", "service", "flag"]
    df = pd.get_dummies(df, columns=cat_cols, prefix=cat_cols)
    feature_cols = [c for c in df.columns if c not in ("label", "split")]

    # Convert all feature columns to float
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(np.float32)

    # ── Split ─────────────────────────────────────────────────
    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]

    # Create validation split from training data
    val_size = int(len(train_df) * config["data"]["val_ratio"])
    val_df = train_df.sample(n=val_size, random_state=42)
    train_df = train_df.drop(val_df.index)

    # ── Normalize ─────────────────────────────────────────────
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols].values).astype(np.float32)
    X_val = scaler.transform(val_df[feature_cols].values).astype(np.float32)
    X_test = scaler.transform(test_df[feature_cols].values).astype(np.float32)

    y_train = train_df["label"].values.astype(np.int64)
    y_val = val_df["label"].values.astype(np.int64)
    y_test = test_df["label"].values.astype(np.int64)

    # ── Class weights (for imbalanced dataset) ────────────────
    unique_classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=unique_classes, y=y_train)
    class_weights = dict(zip(unique_classes.tolist(), weights.tolist()))

    # ── Save ──────────────────────────────────────────────────
    os.makedirs(processed_dir, exist_ok=True)
    np.save(f"{processed_dir}/X_train.npy", X_train)
    np.save(f"{processed_dir}/y_train.npy", y_train)
    np.save(f"{processed_dir}/X_val.npy", X_val)
    np.save(f"{processed_dir}/y_val.npy", y_val)
    np.save(f"{processed_dir}/X_test.npy", X_test)
    np.save(f"{processed_dir}/y_test.npy", y_test)

    joblib.dump(scaler, f"{processed_dir}/scaler.pkl")

    metadata = {
        "n_features": X_train.shape[1],
        "feature_names": feature_cols,
        "class_weights": class_weights,
        "class_names": CLASS_NAMES,
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_test": len(X_test),
        "label_distribution": {
            CLASS_NAMES[k]: int(v) for k, v in zip(*np.unique(y_train, return_counts=True))
        }
    }
    with open(f"{processed_dir}/classifier_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"  ✓ NSL-KDD: train={len(X_train):,} | val={len(X_val):,} | test={len(X_test):,}")
    print(f"  ✓ Features after one-hot encoding: {X_train.shape[1]}")
    print(f"  ✓ Class weights: {class_weights}")

    return metadata


# ─────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────

def preprocess_all(config: dict):
    raw_dir = config["data"]["raw_dir"]
    processed_dir = config["data"]["processed_dir"]

    print(f"\n{'═'*56}")
    print("  CyberMind Preprocessing")
    print(f"{'═'*56}\n")

    # ── Tokenize LM data ──────────────────────────────────────
    combined_path = os.path.join(raw_dir, "all_instruction.jsonl")
    if os.path.exists(combined_path):
        tokenizer = load_tokenizer(config)

        # Save tokenizer
        tok_save_path = os.path.join(processed_dir, "tokenizer")
        os.makedirs(tok_save_path, exist_ok=True)
        if hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(tok_save_path)
        print(f"  ✓ Tokenizer saved → {tok_save_path}")

        preprocessor = InstructionDatasetPreprocessor(tokenizer, config)

        # Split raw data
        _split_jsonl(combined_path, processed_dir, config["data"])

        for split in ["train", "val", "test"]:
            split_path = os.path.join(processed_dir, f"{split}_instruction.jsonl")
            if os.path.exists(split_path):
                preprocessor.process_file(
                    split_path,
                    os.path.join(processed_dir, split)
                )
    else:
        print(f"  ⚠ No instruction data found at {combined_path}")
        print("    Run: python train.py --mode collect\n")

    # ── Preprocess NSL-KDD ────────────────────────────────────
    nsl_path = os.path.join(raw_dir, "nsl_kdd.jsonl")
    if os.path.exists(nsl_path):
        print("\n  Processing NSL-KDD classifier data...")
        preprocess_nsl_kdd(raw_dir, processed_dir, config)
    else:
        print("  ⚠ NSL-KDD not found — skipping classifier preprocessing")

    print(f"\n{'═'*56}")
    print("  ✅ Preprocessing complete")
    print(f"{'═'*56}\n")


def _split_jsonl(input_path: str, output_dir: str, data_config: dict):
    """Split a JSONL file into train/val/test."""
    import random
    random.seed(42)

    with open(input_path) as f:
        lines = f.readlines()

    random.shuffle(lines)
    n = len(lines)
    n_val = int(n * data_config["val_ratio"])
    n_test = int(n * data_config["test_ratio"])

    splits = {
        "test": lines[:n_test],
        "val": lines[n_test:n_test + n_val],
        "train": lines[n_test + n_val:],
    }

    os.makedirs(output_dir, exist_ok=True)
    for split_name, split_lines in splits.items():
        path = os.path.join(output_dir, f"{split_name}_instruction.jsonl")
        with open(path, "w") as f:
            f.writelines(split_lines)
        print(f"  {split_name}: {len(split_lines):,} samples → {path}")
