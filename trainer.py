"""
training/trainer.py

Production-grade training loops:

  LMTrainer:
    - Mixed precision (fp16/bf16) via torch.cuda.amp
    - Gradient accumulation (simulate larger batch without more VRAM)
    - Cosine LR schedule with warmup
    - Early stopping on validation loss
    - Periodic text generation to inspect quality during training
    - Checkpoint management (save best + periodic)

  ClassifierTrainer:
    - Weighted cross-entropy for class imbalance
    - Cosine annealing LR
    - Full per-class precision/recall/F1 metrics
    - Confusion matrix logging
"""

import os
import json
import math
import time
import logging
from pathlib import Path
from typing import Optional
from contextlib import nullcontext

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.classifier import CLASS_NAMES

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# DEVICE & PRECISION SETUP
# ─────────────────────────────────────────────────────────────

def setup_device(config: dict) -> tuple:
    """
    Returns (device, autocast_ctx, scaler).
    autocast_ctx: context manager for mixed precision
    scaler: GradScaler for fp16 (None for fp32/bf16)
    """
    device_cfg = config["training"].get("device", "auto")
    precision = config["training"].get("precision", "fp32")

    if device_cfg == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            gpu = torch.cuda.get_device_properties(0)
            print(f"  GPU: {gpu.name} | {gpu.total_memory/1e9:.1f}GB VRAM")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
            print("  Device: Apple MPS")
        else:
            device = torch.device("cpu")
            print("  Device: CPU (consider a GPU for meaningful training)")
    else:
        device = torch.device(device_cfg)

    # Mixed precision setup
    if device.type == "cuda" and precision == "fp16":
        dtype = torch.float16
        scaler = torch.cuda.amp.GradScaler()
        autocast_ctx = lambda: torch.cuda.amp.autocast(dtype=torch.float16)
        print(f"  Precision: fp16 with GradScaler")
    elif device.type == "cuda" and precision == "bf16":
        dtype = torch.bfloat16
        scaler = None
        autocast_ctx = lambda: torch.cuda.amp.autocast(dtype=torch.bfloat16)
        print(f"  Precision: bf16 (no scaler needed)")
    else:
        dtype = torch.float32
        scaler = None
        autocast_ctx = lambda: nullcontext()
        print(f"  Precision: fp32")

    return device, autocast_ctx, scaler


# ─────────────────────────────────────────────────────────────
# LEARNING RATE SCHEDULE
# ─────────────────────────────────────────────────────────────

class WarmupCosineScheduler:
    """
    Linear warmup → cosine decay to min_lr.
    Applied manually (not via torch.optim.lr_scheduler) for flexibility.
    """

    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    def step(self, step: int):
        if step < self.warmup_steps:
            scale = step / max(1, self.warmup_steps)
        else:
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            scale = self.min_lr / self.base_lrs[0] + (1 - self.min_lr / self.base_lrs[0]) * \
                    0.5 * (1 + math.cos(math.pi * progress))

        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = base_lr * scale


# ─────────────────────────────────────────────────────────────
# LANGUAGE MODEL TRAINER
# ─────────────────────────────────────────────────────────────

class LMTrainer:
    """
    Trainer for the language model (CyberGPT or FineTunedModel).
    """

    def __init__(self, model, tokenizer, config: dict):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config

        self.device, self.autocast, self.scaler = setup_device(config)
        self.model.to(self.device)

        train_cfg = config["training"]
        self.batch_size = train_cfg["batch_size"]
        self.grad_accum = train_cfg["gradient_accumulation_steps"]
        self.effective_batch = self.batch_size * self.grad_accum
        self.grad_clip = train_cfg["gradient_clip"]
        self.eval_steps = train_cfg["eval_steps"]
        self.save_steps = train_cfg["save_steps"]
        self.log_steps = train_cfg["logging_steps"]
        self.patience = train_cfg.get("early_stopping_patience", 5)

        print(f"  Effective batch size: {self.effective_batch} "
              f"({self.batch_size} × {self.grad_accum} grad accum steps)")

        # Optimizer — separate LR for embedding vs rest (common practice)
        no_decay = ["bias", "norm", "embedding"]
        param_groups = [
            {
                "params": [p for n, p in model.named_parameters()
                           if p.requires_grad and not any(nd in n for nd in no_decay)],
                "weight_decay": train_cfg["weight_decay"]
            },
            {
                "params": [p for n, p in model.named_parameters()
                           if p.requires_grad and any(nd in n for nd in no_decay)],
                "weight_decay": 0.0
            },
        ]

        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=train_cfg["learning_rate"],
            betas=tuple(train_cfg["betas"]),
            eps=train_cfg["eps"],
        )

        self.step = 0
        self.best_val_loss = float("inf")
        self.epochs_no_improve = 0

        # TensorBoard
        try:
            from torch.utils.tensorboard import SummaryWriter
            log_dir = os.path.join(config["paths"]["logs"], "lm")
            self.writer = SummaryWriter(log_dir)
            print(f"  TensorBoard: tensorboard --logdir {config['paths']['logs']}")
        except ImportError:
            self.writer = None

        os.makedirs(config["paths"]["checkpoints"], exist_ok=True)

    def _compute_total_steps(self, train_loader: DataLoader, epochs: int) -> int:
        return (len(train_loader) // self.grad_accum) * epochs

    def train_epoch(self, train_loader: DataLoader, scheduler) -> dict:
        self.model.train()
        total_loss = 0.0
        n_tokens = 0
        t0 = time.time()

        self.optimizer.zero_grad()

        for i, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            with self.autocast():
                out = self.model(
                    input_ids=input_ids,
                    labels=labels,
                    attention_mask=attention_mask,
                )
                # HuggingFace models return a ModelOutput with .loss
                # Custom models return logits — compute loss manually
                if hasattr(out, "loss"):
                    loss = out.loss / self.grad_accum
                else:
                    logits = out
                    loss = nn.functional.cross_entropy(
                        logits[:, :-1].contiguous().view(-1, logits.size(-1)),
                        labels[:, 1:].contiguous().view(-1),
                        ignore_index=-100,
                    ) / self.grad_accum

            if self.scaler:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            real_loss = loss.item() * self.grad_accum
            valid_tokens = (labels != -100).sum().item()
            total_loss += real_loss * valid_tokens
            n_tokens += valid_tokens

            # Gradient accumulation: only step every grad_accum batches
            if (i + 1) % self.grad_accum == 0:
                if self.scaler:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()

                self.optimizer.zero_grad()
                scheduler.step(self.step)
                self.step += 1

                if self.step % self.log_steps == 0:
                    lr = self.optimizer.param_groups[0]["lr"]
                    elapsed = time.time() - t0
                    tps = n_tokens / elapsed   # tokens per second
                    ppl = math.exp(min(total_loss / max(n_tokens, 1), 20))
                    print(f"    step={self.step:5d} | loss={real_loss:.4f} | ppl={ppl:.1f} | "
                          f"lr={lr:.2e} | {tps:.0f} tok/s")
                    if self.writer:
                        self.writer.add_scalar("train/loss", real_loss, self.step)
                        self.writer.add_scalar("train/perplexity", ppl, self.step)
                        self.writer.add_scalar("train/lr", lr, self.step)

        avg_loss = total_loss / max(n_tokens, 1)
        return {"loss": avg_loss, "perplexity": math.exp(min(avg_loss, 20))}

    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader) -> dict:
        self.model.eval()
        total_loss, n_tokens = 0.0, 0

        for batch in val_loader:
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            with self.autocast():
                out = self.model(input_ids=input_ids, labels=labels, attention_mask=attention_mask)

            if hasattr(out, "loss"):
                loss = out.loss
            else:
                logits = out
                loss = nn.functional.cross_entropy(
                    logits[:, :-1].contiguous().view(-1, logits.size(-1)),
                    labels[:, 1:].contiguous().view(-1),
                    ignore_index=-100,
                )

            valid_tokens = (labels != -100).sum().item()
            total_loss += loss.item() * valid_tokens
            n_tokens += valid_tokens

        avg_loss = total_loss / max(n_tokens, 1)
        return {"val_loss": avg_loss, "val_perplexity": math.exp(min(avg_loss, 20))}

    def _generate_sample(self, prompt: str = "What is SQL injection?") -> str:
        """Generate a sample response to inspect quality during training."""
        self.model.eval()
        from data.collector import SYSTEM_PROMPT

        full_prompt = (
            f"### System:\n{SYSTEM_PROMPT}\n\n"
            f"### Question:\n{prompt}\n\n"
            f"### Answer:\n"
        )

        input_ids = torch.tensor(
            [self.tokenizer.encode(full_prompt, add_special_tokens=False)],
            device=self.device
        )

        gen_kwargs = dict(self.config["inference"])
        gen_kwargs["max_new_tokens"] = 150
        gen_kwargs["eos_token_id"] = self.tokenizer.eos_token_id
        gen_kwargs["pad_token_id"] = self.tokenizer.pad_token_id

        with torch.no_grad():
            output_ids = self.model.generate(input_ids, **gen_kwargs)

        generated = output_ids[0][input_ids.shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True)

    def save_checkpoint(self, metrics: dict, tag: str = "best"):
        path = os.path.join(self.config["paths"]["checkpoints"], f"lm_{tag}")
        os.makedirs(path, exist_ok=True)

        # Save model (HF format or state dict)
        if hasattr(self.model, "save_pretrained"):
            self.model.save_pretrained(path)
        else:
            torch.save(self.model.state_dict(), os.path.join(path, "model.pt"))

        # Save optimizer + step
        torch.save({
            "step": self.step,
            "optimizer": self.optimizer.state_dict(),
            "metrics": metrics,
        }, os.path.join(path, "training_state.pt"))

        with open(os.path.join(path, "metrics.json"), "w") as f:
            json.dump({**metrics, "step": self.step}, f, indent=2)

        print(f"  ✓ Checkpoint → {path}")

    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        epochs = self.config["training"]["epochs"]
        total_steps = self._compute_total_steps(train_loader, epochs)
        warmup_steps = int(total_steps * self.config["training"].get("warmup_ratio", 0.05))

        scheduler = WarmupCosineScheduler(
            self.optimizer, warmup_steps=warmup_steps, total_steps=total_steps
        )

        print(f"\n  ─── LM Training ───────────────────────────────────")
        print(f"  Epochs: {epochs} | Steps: {total_steps:,} | Warmup: {warmup_steps:,}")

        for epoch in range(epochs):
            print(f"\n  Epoch {epoch + 1}/{epochs}")
            t0 = time.time()

            train_metrics = self.train_epoch(train_loader, scheduler)

            if (epoch + 1) % max(1, epochs // 10) == 0 or epoch == 0:
                val_metrics = self.evaluate(val_loader)
                elapsed = time.time() - t0

                print(f"  Train loss={train_metrics['loss']:.4f} ppl={train_metrics['perplexity']:.1f} | "
                      f"Val loss={val_metrics['val_loss']:.4f} ppl={val_metrics['val_perplexity']:.1f} | "
                      f"{elapsed:.0f}s")

                if self.writer:
                    self.writer.add_scalar("val/loss", val_metrics["val_loss"], self.step)
                    self.writer.add_scalar("val/perplexity", val_metrics["val_perplexity"], self.step)

                # Generate a sample to inspect quality
                sample = self._generate_sample()
                print(f"\n  Sample: {sample[:200]}...\n")
                if self.writer:
                    self.writer.add_text("samples", sample, self.step)

                # Early stopping
                if val_metrics["val_loss"] < self.best_val_loss - 1e-4:
                    self.best_val_loss = val_metrics["val_loss"]
                    self.epochs_no_improve = 0
                    self.save_checkpoint({**train_metrics, **val_metrics}, tag="best")
                    print(f"  ★ New best (val_loss={self.best_val_loss:.4f})")
                else:
                    self.epochs_no_improve += 1
                    if self.epochs_no_improve >= self.patience:
                        print(f"  ⚠ Early stopping (no improvement for {self.patience} evals)")
                        break

            # Periodic checkpoint
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(train_metrics, tag=f"epoch{epoch+1}")

        print(f"\n  ✅ LM training complete | best val_loss={self.best_val_loss:.4f}")


# ─────────────────────────────────────────────────────────────
# CLASSIFIER TRAINER
# ─────────────────────────────────────────────────────────────

class ClassifierTrainer:

    def __init__(self, model, config: dict):
        self.model = model
        self.config = config
        self.device, self.autocast, self.scaler = setup_device(config)
        self.model.to(self.device)

        # Move class weights to device
        if model.class_weights is not None:
            model.criterion.weight = model.criterion.weight.to(self.device)

        cfg = config["classifier"]["training"]

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        self.best_val_f1 = 0.0
        os.makedirs(config["paths"]["checkpoints"], exist_ok=True)

    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        cfg = self.config["classifier"]["training"]
        epochs = cfg["epochs"]

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=1e-6
        )

        print(f"\n  ─── Classifier Training ───────────────────────────")
        print(f"  Epochs: {epochs}")

        for epoch in range(epochs):
            # ── Train ─────────────────────────────────────────
            self.model.train()
            total_loss, correct, total = 0.0, 0, 0

            for X, y in train_loader:
                X, y = X.to(self.device), y.to(self.device)
                logits = self.model(X)
                loss = self.model.compute_loss(logits, y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item() * len(y)
                correct += (logits.argmax(1) == y).sum().item()
                total += len(y)

            scheduler.step()
            train_acc = correct / total
            train_loss = total_loss / total

            # ── Validate ──────────────────────────────────────
            if (epoch + 1) % 10 == 0 or epoch == 0:
                metrics = self._evaluate(val_loader)
                macro_f1 = metrics["macro_f1"]

                print(f"  Epoch {epoch+1:3d}/{epochs} | "
                      f"loss={train_loss:.4f} acc={train_acc:.2%} | "
                      f"val_acc={metrics['accuracy']:.2%} macro_f1={macro_f1:.3f}")

                for cls_id, cls_name in CLASS_NAMES.items():
                    f1 = metrics["per_class_f1"].get(cls_id, 0)
                    print(f"    {cls_name:10s}: F1={f1:.3f}")

                if macro_f1 > self.best_val_f1:
                    self.best_val_f1 = macro_f1
                    self._save(metrics)
                    print(f"  ★ New best macro F1: {self.best_val_f1:.3f}")

        print(f"\n  ✅ Classifier training complete | best macro F1={self.best_val_f1:.3f}")

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader) -> dict:
        self.model.eval()
        all_preds, all_targets = [], []

        for X, y in loader:
            X, y = X.to(self.device), y.to(self.device)
            preds = self.model(X).argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(y.cpu().tolist())

        from sklearn.metrics import precision_recall_fscore_support, accuracy_score
        num_classes = self.model.num_classes
        p, r, f1, _ = precision_recall_fscore_support(
            all_targets, all_preds, labels=list(range(num_classes)), zero_division=0
        )
        macro_f1 = f1.mean()
        accuracy = accuracy_score(all_targets, all_preds)

        return {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "per_class_f1": {i: float(f1[i]) for i in range(num_classes)},
            "per_class_precision": {i: float(p[i]) for i in range(num_classes)},
            "per_class_recall": {i: float(r[i]) for i in range(num_classes)},
        }

    def _save(self, metrics: dict):
        path = os.path.join(self.config["paths"]["checkpoints"], "classifier_best.pt")
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "metrics": metrics,
        }, path)
        print(f"  ✓ Classifier checkpoint → {path}")
