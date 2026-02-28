"""
utils/helpers.py

Shared utilities used across the CyberMind codebase:
  - Checkpoint management (save, load, list)
  - Metrics formatting and pretty-printing
  - Progress tracking
  - Safe JSON loading
  - Token counting
  - Hardware info
"""

import os
import json
import time
import logging
import torch
import numpy as np
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# CHECKPOINT MANAGEMENT
# ─────────────────────────────────────────────────────────────

def save_json(data: dict, path: str):
    """Atomically save a dict to JSON (write to temp, then rename)."""
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=str)
    os.replace(tmp, path)


def load_json(path: str, default=None):
    """Load JSON file, returning default if missing or corrupt."""
    if not os.path.exists(path):
        return default
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"Could not load {path}: {e}")
        return default


def list_checkpoints(checkpoint_dir: str) -> list[dict]:
    """
    List all checkpoints with their metrics.
    Returns list of dicts sorted by step descending.
    """
    ckpts = []
    if not os.path.exists(checkpoint_dir):
        return ckpts

    for entry in os.scandir(checkpoint_dir):
        if not entry.is_dir():
            continue
        metrics_path = os.path.join(entry.path, "metrics.json")
        state_path = os.path.join(entry.path, "training_state.pt")
        if os.path.exists(state_path):
            metrics = load_json(metrics_path, {})
            ckpts.append({
                "path": entry.path,
                "name": entry.name,
                "step": metrics.get("step", 0),
                "val_loss": metrics.get("val_loss", float("inf")),
                "val_perplexity": metrics.get("val_perplexity", float("inf")),
                "mtime": entry.stat().st_mtime,
            })

    ckpts.sort(key=lambda x: x["step"], reverse=True)
    return ckpts


def find_best_checkpoint(checkpoint_dir: str, model_type: str = "lm") -> Optional[str]:
    """Find the best checkpoint directory for a given model type."""
    best_path = os.path.join(checkpoint_dir, f"{model_type}_best")
    if os.path.exists(best_path):
        return best_path

    # Fall back to most recent
    ckpts = [c for c in list_checkpoints(checkpoint_dir) if model_type in c["name"]]
    if ckpts:
        return ckpts[0]["path"]

    return None


# ─────────────────────────────────────────────────────────────
# METRICS & DISPLAY
# ─────────────────────────────────────────────────────────────

class AverageMeter:
    """
    Tracks a running average of a metric.
    Useful for computing epoch-level averages in training loops.

    Usage:
        loss_meter = AverageMeter("loss")
        for batch in loader:
            loss = compute_loss(batch)
            loss_meter.update(loss.item(), n=len(batch))
        print(loss_meter)  # "loss: 0.4231 (avg)"
    """

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0.0
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count else 0.0

    def __repr__(self):
        return f"{self.name}: {self.val:.4f} (avg={self.avg:.4f}, n={self.count})"


class Timer:
    """Simple wall-clock timer with lap support."""

    def __init__(self):
        self._start = time.time()
        self._laps = []

    def lap(self, label: str = ""):
        now = time.time()
        elapsed = now - self._start
        self._laps.append((label, elapsed))
        return elapsed

    def elapsed(self) -> float:
        return time.time() - self._start

    def summary(self) -> str:
        lines = []
        prev = 0.0
        for label, t in self._laps:
            lines.append(f"  {label:30s}: {t - prev:.2f}s (total {t:.2f}s)")
            prev = t
        return "\n".join(lines)


def format_metrics(metrics: dict, prefix: str = "") -> str:
    """Format a metrics dict as a compact string for logging."""
    parts = []
    for k, v in metrics.items():
        if isinstance(v, float):
            if "accuracy" in k or "f1" in k or "precision" in k or "recall" in k:
                parts.append(f"{k}={v:.2%}")
            else:
                parts.append(f"{k}={v:.4f}")
        elif isinstance(v, int):
            parts.append(f"{k}={v:,}")
        else:
            parts.append(f"{k}={v}")
    s = " | ".join(parts)
    return f"{prefix}{s}" if prefix else s


def print_metrics_table(metrics: dict, title: str = "Metrics"):
    """Print metrics as an aligned table."""
    width = 52
    print(f"\n  ┌{'─' * width}┐")
    print(f"  │  {title:<{width - 2}}│")
    print(f"  ├{'─' * width}┤")
    for k, v in metrics.items():
        if isinstance(v, dict):
            print(f"  │  {k + ':':20s}{'─'*28}│")
            for sk, sv in v.items():
                val_str = f"{sv:.2%}" if isinstance(sv, float) else str(sv)
                print(f"  │    {str(sk):18s} {val_str:>25}  │")
        else:
            if isinstance(v, float):
                val_str = f"{v:.4f}" if abs(v) < 1000 else f"{v:.2e}"
            else:
                val_str = str(v)
            print(f"  │  {str(k):25s} {val_str:>23}  │")
    print(f"  └{'─' * width}┘\n")


# ─────────────────────────────────────────────────────────────
# TOKEN COUNTING
# ─────────────────────────────────────────────────────────────

def count_tokens(text: str, tokenizer=None) -> int:
    """
    Count tokens in a string.
    Uses the provided tokenizer if given, otherwise estimates
    using the ~4 chars/token rule of thumb.
    """
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return max(1, len(text) // 4)


def truncate_to_tokens(text: str, max_tokens: int, tokenizer=None) -> str:
    """Truncate text to fit within a token budget."""
    if count_tokens(text, tokenizer) <= max_tokens:
        return text

    if tokenizer is not None:
        ids = tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
        return tokenizer.decode(ids, skip_special_tokens=True)

    # Approximate: truncate by characters
    return text[: max_tokens * 4]


# ─────────────────────────────────────────────────────────────
# HARDWARE INFO
# ─────────────────────────────────────────────────────────────

def get_hardware_info() -> dict:
    """Return a dict describing available compute resources."""
    info = {
        "python": __import__("sys").version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "mps_available": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
    }

    if torch.cuda.is_available():
        gpus = []
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append({
                "name": props.name,
                "vram_gb": round(props.total_memory / 1e9, 1),
                "compute": f"{props.major}.{props.minor}",
                "bf16_support": props.major >= 8,  # Ampere and newer
            })
        info["gpus"] = gpus

    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
        info["cpu_cores"] = psutil.cpu_count(logical=False)
    except ImportError:
        pass

    return info


def print_hardware_info():
    info = get_hardware_info()
    print(f"\n  Hardware:")
    print(f"    PyTorch:  {info['torch']}")
    if info.get("gpus"):
        for i, g in enumerate(info["gpus"]):
            bf16 = "bf16✓" if g["bf16_support"] else "bf16✗"
            print(f"    GPU {i}:    {g['name']} ({g['vram_gb']}GB, {bf16})")
    elif info["mps_available"]:
        print(f"    Device:   Apple Silicon MPS")
    else:
        print(f"    Device:   CPU only")

    if info.get("ram_gb"):
        print(f"    RAM:      {info['ram_gb']}GB ({info.get('cpu_cores', '?')} cores)")


# ─────────────────────────────────────────────────────────────
# DATASET STATISTICS
# ─────────────────────────────────────────────────────────────

def compute_dataset_stats(sequences: np.ndarray, pad_id: int = 0) -> dict:
    """
    Compute statistics about a tokenized dataset.
    sequences: int array [N, max_len]
    """
    lengths = (sequences != pad_id).sum(axis=1)
    return {
        "n_samples": len(sequences),
        "mean_length": float(lengths.mean()),
        "median_length": float(np.median(lengths)),
        "max_length": int(lengths.max()),
        "min_length": int(lengths.min()),
        "total_tokens": int(lengths.sum()),
        "padded_tokens": int((sequences == pad_id).sum()),
        "padding_fraction": float((sequences == pad_id).sum() / sequences.size),
    }


def estimate_training_time(
    n_samples: int,
    batch_size: int,
    grad_accum: int,
    epochs: int,
    seconds_per_step: float = 1.0,
) -> str:
    """
    Estimate total training time.
    seconds_per_step: benchmark on your hardware first (print step timing).
    """
    steps_per_epoch = n_samples // (batch_size * grad_accum)
    total_steps = steps_per_epoch * epochs
    total_seconds = total_steps * seconds_per_step

    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)

    return (
        f"{total_steps:,} steps "
        f"({steps_per_epoch:,}/epoch × {epochs} epochs) "
        f"≈ {hours}h {minutes}m at {seconds_per_step:.2f}s/step"
    )
