"""
models/classifier.py

Intrusion detection / malware classification neural network.
Supports:
  - Configurable MLP with BN and residual connections
  - Class-weighted loss for imbalanced datasets
  - Label smoothing
  - Per-class metrics (precision, recall, F1)
"""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


CLASS_NAMES = {0: "Normal", 1: "DoS", 2: "Probe", 3: "R2L", 4: "U2R"}

THREAT_LEVELS = {0: "NONE", 1: "HIGH", 2: "MEDIUM", 3: "HIGH", 4: "CRITICAL"}
THREAT_COLORS = {
    "NONE": "\033[92m",     # Green
    "MEDIUM": "\033[93m",   # Yellow
    "HIGH": "\033[91m",     # Red
    "CRITICAL": "\033[95m", # Magenta
}


class ResidualBlock(nn.Module):
    """
    MLP block with optional residual connection.
    Residual connections help with gradient flow in deep networks.
    The skip connection is only added when input/output dims match.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float, batch_norm: bool):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim) if batch_norm else nn.Identity()
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.linear(x))) + self.residual(x)


class CyberClassifier(nn.Module):
    """
    Deep MLP for network intrusion detection.
    """

    def __init__(
        self,
        input_features: int,
        hidden_layers: list,
        num_classes: int = 5,
        dropout: float = 0.3,
        batch_norm: bool = True,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.class_weights = class_weights

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_features, hidden_layers[0]),
            nn.BatchNorm1d(hidden_layers[0]) if batch_norm else nn.Identity(),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Residual hidden layers
        self.hidden = nn.Sequential(*[
            ResidualBlock(hidden_layers[i], hidden_layers[i + 1], dropout, batch_norm)
            for i in range(len(hidden_layers) - 1)
        ])

        # Classifier head
        self.head = nn.Linear(hidden_layers[-1], num_classes)

        # Loss function with label smoothing
        # Label smoothing reduces overconfidence — instead of 0/1 targets,
        # uses 0.05/0.95 etc. Improves calibration.
        self.criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=label_smoothing,
            ignore_index=-100,
        )

        n = sum(p.numel() for p in self.parameters())
        arch_str = f"{input_features}→{'→'.join(map(str, hidden_layers))}→{num_classes}"
        print(f"  CyberClassifier | {n:,} params | {arch_str}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.hidden(x)
        return self.head(x)

    def compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.criterion(logits, targets)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> dict:
        """Full inference with probabilities and human-readable output."""
        self.eval()
        logits = self(x)
        probs = F.softmax(logits, dim=-1)
        confidence, predicted = probs.max(dim=-1)

        results = []
        for i in range(len(predicted)):
            cls = predicted[i].item()
            conf = confidence[i].item()
            threat = THREAT_LEVELS.get(cls, "UNKNOWN")
            color = THREAT_COLORS.get(threat, "")
            reset = "\033[0m"

            results.append({
                "class_id": cls,
                "class_name": CLASS_NAMES.get(cls, "Unknown"),
                "confidence": conf,
                "threat_level": threat,
                "is_attack": cls != 0,
                "probabilities": {CLASS_NAMES[j]: float(probs[i, j]) for j in range(self.num_classes)},
                "recommendation": self._get_recommendation(cls, conf),
                "color": color,
                "reset": reset,
            })
        return results[0] if len(results) == 1 else results

    @staticmethod
    def _get_recommendation(class_id: int, confidence: float) -> str:
        if confidence < 0.6:
            return "Low confidence — flag for analyst review."
        return {
            0: "Traffic appears normal. Continue monitoring.",
            1: "DoS attack detected. Block source, alert NOC, activate DDoS mitigation.",
            2: "Reconnaissance detected. Harden exposed services, monitor for follow-up.",
            3: "R2L attack detected. Audit remote access logs, revoke compromised credentials.",
            4: "Privilege escalation attempt. Isolate host immediately — initiate IR.",
        }.get(class_id, "Suspicious. Investigate.")


def build_classifier(config: dict, metadata_path: Optional[str] = None) -> CyberClassifier:
    """
    Build classifier from config, optionally loading class weights from metadata.
    """
    cfg = config["classifier"]

    class_weights = None
    n_features = cfg["input_features"]

    # Load actual feature count and class weights from preprocessing metadata
    if metadata_path and __import__("os").path.exists(metadata_path):
        with open(metadata_path) as f:
            meta = json.load(f)
        n_features = meta["n_features"]
        if cfg.get("class_weights") == "balanced":
            weight_dict = meta["class_weights"]
            weights = torch.tensor([weight_dict[str(i)] for i in range(cfg["num_classes"])])
            class_weights = weights
            print(f"  Class weights: {weight_dict}")

    return CyberClassifier(
        input_features=n_features,
        hidden_layers=cfg["hidden_layers"],
        num_classes=cfg["num_classes"],
        dropout=cfg["dropout"],
        batch_norm=cfg.get("batch_norm", True),
        class_weights=class_weights,
        label_smoothing=cfg.get("label_smoothing", 0.0),
    )
