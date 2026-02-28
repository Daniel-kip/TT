"""
evaluate.py — CyberMind Evaluation Suite

Comprehensive evaluation for both models:

  LM Evaluation:
    - Perplexity on test set
    - ROUGE-L on generated answers vs reference answers
    - Sample generation inspection
    - Latency benchmarking

  Classifier Evaluation:
    - Accuracy, macro/weighted F1, precision, recall
    - Full per-class breakdown
    - Confusion matrix
    - ROC AUC per class

Usage:
  python evaluate.py                    # Evaluate both models
  python evaluate.py --model lm         # Language model only
  python evaluate.py --model classifier # Classifier only
  python evaluate.py --model lm --samples 20  # Generate 20 sample answers
"""

import os
import sys
import json
import time
import argparse
import logging
import torch
import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────
# LM EVALUATION
# ─────────────────────────────────────────────────────────────

def evaluate_lm(config: dict, n_samples: int = 10):
    """
    Evaluate the language model:
      1. Perplexity on test split
      2. ROUGE-L on sampled Q&A pairs
      3. Latency (tokens/sec)
    """
    from data.dataset import CyberTextDataset
    from data.preprocessor import load_tokenizer
    from training.trainer import setup_device
    from utils.helpers import print_metrics_table, Timer
    from torch.utils.data import DataLoader
    import torch.nn.functional as F

    print("\n" + "═" * 56)
    print("  Language Model Evaluation")
    print("═" * 56)

    device, autocast, _ = setup_device(config)
    processed_dir = config["data"]["processed_dir"]
    ckpt_dir = os.path.join(config["paths"]["checkpoints"], "lm_best")

    if not os.path.exists(ckpt_dir):
        print(f"\n  ✗ No LM checkpoint found at {ckpt_dir}")
        print("  Run: python train.py train lm")
        return {}

    # Load tokenizer + model
    tokenizer = load_tokenizer(config)
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(ckpt_dir)

        # Load LoRA adapters if present
        lora_path = os.path.join(ckpt_dir, "lora_adapters.pt")
        if os.path.exists(lora_path):
            state = torch.load(lora_path, map_location=device)
            model.load_state_dict(state, strict=False)
            print("  ✓ LoRA adapters loaded")
    except Exception as e:
        print(f"  ✗ Could not load model: {e}")
        return {}

    model.to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Model: {n_params:.1f}M parameters")

    # ── 1. Perplexity ─────────────────────────────────────────
    print("\n  Computing test perplexity...")
    try:
        test_ds = CyberTextDataset(processed_dir, "test")
        test_loader = DataLoader(test_ds, batch_size=config["training"]["batch_size"],
                                  shuffle=False, num_workers=2)
        total_loss, total_tokens = 0.0, 0

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                attention_mask = batch["attention_mask"].to(device)

                with autocast():
                    out = model(input_ids=input_ids, labels=labels,
                                attention_mask=attention_mask)

                valid = (labels != -100).sum().item()
                total_loss += out.loss.item() * valid
                total_tokens += valid

        avg_loss = total_loss / max(total_tokens, 1)
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        print(f"  Test loss: {avg_loss:.4f} | Perplexity: {perplexity:.2f}")

    except FileNotFoundError:
        print("  ✗ Test data not found. Run preprocessing first.")
        perplexity = None

    # ── 2. ROUGE-L on sample generations ─────────────────────
    print(f"\n  Generating {n_samples} sample answers for ROUGE evaluation...")

    test_questions = [
        ("What is SQL injection?",
         "SQL injection is a code injection attack where malicious SQL statements are inserted into input fields to manipulate a database."),
        ("How does ransomware work?",
         "Ransomware encrypts victim files and demands payment for the decryption key."),
        ("What is the MITRE ATT&CK framework?",
         "MITRE ATT&CK is a knowledge base of adversary tactics, techniques, and procedures based on real-world observations."),
        ("What is a buffer overflow?",
         "A buffer overflow occurs when data written to a buffer exceeds its size, overwriting adjacent memory."),
        ("What is phishing?",
         "Phishing is a social engineering attack where attackers impersonate legitimate entities to steal credentials or install malware."),
    ]

    from data.collector import SYSTEM_PROMPT

    rouge_scores = []
    latencies = []
    generated_samples = []

    for i, (question, reference) in enumerate(test_questions[:n_samples]):
        prompt = (
            f"### System:\n{SYSTEM_PROMPT}\n\n"
            f"### Question:\n{question}\n\n"
            f"### Answer:\n"
        )
        inputs = tokenizer(prompt, return_tensors="pt",
                           truncation=True, max_length=512).to(device)

        gen_cfg = config.get("inference", {})
        t0 = time.time()

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=gen_cfg.get("max_new_tokens", 150),
                temperature=gen_cfg.get("temperature", 0.7),
                top_p=gen_cfg.get("top_p", 0.9),
                do_sample=gen_cfg.get("do_sample", True),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        latency = time.time() - t0
        n_new = output_ids.shape[1] - inputs["input_ids"].shape[1]
        latencies.append(latency)

        answer = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()

        # Clean answer truncate at any stop patterns
        for stop in ["### Question:", "### System:", "### Answer:"]:
            if stop in answer:
                answer = answer[:answer.index(stop)].strip()

        # Compute ROUGE-L
        rouge = _rouge_l(answer, reference)
        rouge_scores.append(rouge)

        generated_samples.append({
            "question": question,
            "reference": reference,
            "generated": answer,
            "rouge_l": rouge,
            "latency_s": round(latency, 3),
            "tokens_per_sec": round(n_new / max(latency, 0.001), 1),
        })

        print(f"  [{i+1}/{min(n_samples, len(test_questions))}] "
              f"ROUGE-L={rouge:.3f} | {n_new/max(latency,0.001):.0f} tok/s")

    avg_rouge = np.mean(rouge_scores) if rouge_scores else 0.0
    avg_latency = np.mean(latencies) if latencies else 0.0

    metrics = {
        "perplexity": round(perplexity, 3) if perplexity else "N/A",
        "avg_rouge_l": round(avg_rouge, 4),
        "avg_latency_s": round(avg_latency, 3),
        "avg_tokens_per_sec": round(
            np.mean([s["tokens_per_sec"] for s in generated_samples]), 1
        ) if generated_samples else 0,
    }

    print_metrics_table(metrics, title="LM Evaluation Results")

    # Save results
    out_dir = config["paths"].get("outputs", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, "lm_evaluation.json")
    with open(result_path, "w") as f:
        json.dump({"metrics": metrics, "samples": generated_samples}, f, indent=2)
    print(f"  Results saved → {result_path}")

    # Print sample outputs
    print("\n  ── Sample Generations ────────────────────────────")
    for s in generated_samples[:3]:
        print(f"\n  Q: {s['question']}")
        print(f"  A: {s['generated'][:300]}{'...' if len(s['generated']) > 300 else ''}")
        print(f"  ROUGE-L: {s['rouge_l']:.3f}")

    return metrics


def _rouge_l(hypothesis: str, reference: str) -> float:
    """
    Compute ROUGE-L (Longest Common Subsequence) F1 score.
    Pure Python implementation — no extra dependencies.
    """
    h_tokens = hypothesis.lower().split()
    r_tokens = reference.lower().split()

    if not h_tokens or not r_tokens:
        return 0.0

    # LCS length via dynamic programming
    m, n = len(h_tokens), len(r_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if h_tokens[i - 1] == r_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_len = dp[m][n]
    precision = lcs_len / m
    recall = lcs_len / n
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ─────────────────────────────────────────────────────────────
# CLASSIFIER EVALUATION
# ─────────────────────────────────────────────────────────────

def evaluate_classifier(config: dict):
    """
    Full classifier evaluation:
      - Accuracy, macro/weighted F1, precision, recall
      - Per-class metrics table
      - Confusion matrix
      - ROC AUC (one-vs-rest)
    """
    from data.dataset import CyberClassifierDataset
    from models.classifier import build_classifier, CLASS_NAMES
    from training.trainer import setup_device
    from utils.helpers import print_metrics_table
    from torch.utils.data import DataLoader

    print("\n" + "═" * 56)
    print("  Classifier Evaluation")
    print("═" * 56)

    device, _, _ = setup_device(config)
    processed_dir = config["data"]["processed_dir"]
    meta_path = os.path.join(processed_dir, "classifier_metadata.json")
    ckpt_path = os.path.join(config["paths"]["checkpoints"], "classifier_best.pt")

    if not os.path.exists(ckpt_path):
        print(f"\n  ✗ No classifier checkpoint: {ckpt_path}")
        print("  Run: python train.py train classifier")
        return {}

    # Load model
    model = build_classifier(config, metadata_path=meta_path)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # Load test data
    try:
        test_ds = CyberClassifierDataset(processed_dir, "test")
    except FileNotFoundError:
        print("  ✗ Test data not found. Run preprocessing first.")
        return {}

    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False, num_workers=2)

    all_preds, all_targets, all_probs = [], [], []

    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            probs = torch.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1)

            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(y.cpu().tolist())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)

    # ── Sklearn metrics ───────────────────────────────────────
    try:
        from sklearn.metrics import (
            classification_report, confusion_matrix,
            accuracy_score, roc_auc_score
        )
        sklearn_available = True
    except ImportError:
        sklearn_available = False
        print("  ⚠ sklearn not installed. Install for full metrics.")

    # Accuracy
    accuracy = (all_preds == all_targets).mean()
    print(f"\n  Test Accuracy: {accuracy:.4f} ({accuracy:.2%})")

    if sklearn_available:
        # Per-class precision, recall, F1
        target_names = [CLASS_NAMES[i] for i in range(model.num_classes)]
        report = classification_report(
            all_targets, all_preds,
            target_names=target_names,
            digits=4,
            zero_division=0
        )
        print(f"\n  Classification Report:\n")
        for line in report.splitlines():
            print(f"    {line}")

        # Confusion matrix
        cm = confusion_matrix(all_targets, all_preds)
        print(f"\n  Confusion Matrix (rows=true, cols=pred):")
        header = "         " + " ".join(f"{n[:6]:>7}" for n in target_names)
        print(f"    {header}")
        for i, row in enumerate(cm):
            row_str = " ".join(f"{v:>7}" for v in row)
            print(f"    {target_names[i][:8]:>8} {row_str}")

        # ROC AUC (one-vs-rest, macro average)
        try:
            auc = roc_auc_score(all_targets, all_probs, multi_class="ovr", average="macro")
            print(f"\n  Macro ROC AUC: {auc:.4f}")
        except Exception:
            auc = None

        # Extract per-class F1 from sklearn
        from sklearn.metrics import f1_score, precision_score, recall_score
        per_class_f1 = f1_score(all_targets, all_preds, average=None, zero_division=0)
        per_class_p = precision_score(all_targets, all_preds, average=None, zero_division=0)
        per_class_r = recall_score(all_targets, all_preds, average=None, zero_division=0)

        macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
        weighted_f1 = f1_score(all_targets, all_preds, average="weighted", zero_division=0)

        metrics = {
            "accuracy": round(float(accuracy), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(float(weighted_f1), 4),
            "macro_roc_auc": round(float(auc), 4) if auc else "N/A",
            "per_class_f1": {
                CLASS_NAMES[i]: round(float(per_class_f1[i]), 4)
                for i in range(len(per_class_f1))
            },
        }

    else:
        metrics = {"accuracy": round(float(accuracy), 4)}

    # Save results
    out_dir = config["paths"].get("outputs", "outputs")
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, "classifier_evaluation.json")
    with open(result_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Results saved → {result_path}")

    return metrics


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CyberMind Evaluation Suite")
    parser.add_argument("--model", choices=["lm", "classifier", "both"], default="both")
    parser.add_argument("--samples", type=int, default=10, help="LM sample generations")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)

    from utils.helpers import print_hardware_info
    print_hardware_info()

    results = {}

    if args.model in ("lm", "both"):
        results["lm"] = evaluate_lm(config, n_samples=args.samples)

    if args.model in ("classifier", "both"):
        results["classifier"] = evaluate_classifier(config)

    print("\n" + "═" * 56)
    print("  Evaluation complete.")
    print("═" * 56 + "\n")

    return results


if __name__ == "__main__":
    main()
