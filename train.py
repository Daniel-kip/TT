"""
train.py — CyberMind v2 Main Entry Point

Usage:
  python train.py collect             # Collect data from all sources
  python train.py preprocess          # Tokenize + preprocess data
  python train.py train               # Train both LM + classifier
  python train.py train lm            # Train language model only
  python train.py train classifier    # Train classifier only
  python train.py evaluate            # Evaluate on test sets
  python train.py chat                # Launch interactive CLI
"""

import os
import sys
import argparse
import logging
import random
import yaml
import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cmd_collect(config):
    from data.collector import collect_all
    collect_all(config)


def cmd_preprocess(config):
    from data.preprocessor import preprocess_all
    preprocess_all(config)


def cmd_train_lm(config):
    from data.dataset import CyberTextDataset
    from models.transformer import build_model
    from training.trainer import LMTrainer
    from torch.utils.data import DataLoader
    from data.preprocessor import load_tokenizer

    processed_dir = config["data"]["processed_dir"]
    tokenizer = load_tokenizer(config)

    train_ds = CyberTextDataset(processed_dir, "train")
    val_ds = CyberTextDataset(processed_dir, "val")

    bs = config["training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)

    # Resize model embeddings if we added special tokens
    model = build_model(config, vocab_size=len(tokenizer))
    if hasattr(model, "model") and hasattr(model.model, "resize_token_embeddings"):
        model.model.resize_token_embeddings(len(tokenizer))

    trainer = LMTrainer(model, tokenizer, config)
    trainer.train(train_loader, val_loader)


def cmd_train_classifier(config):
    from data.dataset import CyberClassifierDataset
    from models.classifier import build_classifier
    from training.trainer import ClassifierTrainer
    from torch.utils.data import DataLoader

    processed_dir = config["data"]["processed_dir"]
    meta_path = os.path.join(processed_dir, "classifier_metadata.json")

    train_ds = CyberClassifierDataset(processed_dir, "train")
    val_ds = CyberClassifierDataset(processed_dir, "val")

    bs = config["classifier"]["training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)

    model = build_classifier(config, metadata_path=meta_path)
    trainer = ClassifierTrainer(model, config)
    trainer.train(train_loader, val_loader)


def cmd_evaluate(config):
    from evaluate import evaluate_lm, evaluate_classifier
    from utils.helpers import print_hardware_info
    print_hardware_info()
    evaluate_lm(config)
    evaluate_classifier(config)


def cmd_chat(config):
    from interface.chat import run_chat
    run_chat(config)


def main():
    parser = argparse.ArgumentParser(prog="CyberMind v2")
    parser.add_argument("command", choices=["collect", "preprocess", "train", "evaluate", "chat"])
    parser.add_argument("target", nargs="?", choices=["lm", "classifier"], default=None)
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["training"]["seed"])

    for path in config["paths"].values():
        os.makedirs(path, exist_ok=True)
    os.makedirs(config["data"]["raw_dir"], exist_ok=True)
    os.makedirs(config["data"]["processed_dir"], exist_ok=True)

    if args.command != "chat":
        from utils.helpers import print_hardware_info
        print_hardware_info()

    dispatch = {
        "collect":    lambda: cmd_collect(config),
        "preprocess": lambda: cmd_preprocess(config),
        "train":      lambda: (
            cmd_train_lm(config) if args.target == "lm"
            else cmd_train_classifier(config) if args.target == "classifier"
            else (cmd_train_classifier(config), cmd_train_lm(config))
        ),
        "evaluate":   lambda: cmd_evaluate(config),
        "chat":       lambda: cmd_chat(config),
    }

    dispatch[args.command]()
    print("\n  ✅ Done.\n")


if __name__ == "__main__":
    main()
