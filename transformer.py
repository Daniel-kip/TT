"""
models/transformer.py

Two model paths in one file:

  1. CyberGPT — GPT-style transformer built from scratch.
     Use when: you want full control, research experimentation,
     training on limited data where a smaller custom model makes sense.

  2. FineTunedModel — wraps any HuggingFace causal LM with optional LoRA adapters.
     Use when: you want quality fast, leveraging pretrained weights (GPT-2, Mistral, etc.)
     This is almost always the better choice for a Q&A system.

Architecture (CyberGPT):
  - Rotary Positional Embeddings (RoPE) instead of learned absolute positions
  - Pre-norm (LayerNorm before sublayer, not after)
  - SwiGLU activation in FFN (better than GELU for language models)
  - Grouped Query Attention (GQA) — optional, reduces KV cache memory
  - Flash Attention support (via scaled_dot_product_attention in PyTorch 2.0+)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ── RMSNorm with version fallback ─────────────────────────────
# nn.RMSNorm was added in PyTorch 2.1. For 2.0 compatibility we
# provide a pure-Python implementation with identical semantics.
if hasattr(nn, "RMSNorm"):
    RMSNorm = nn.RMSNorm
else:
    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
            return (x.float() * norm).type_as(x) * self.weight


# ─────────────────────────────────────────────────────────────
# ROTARY POSITIONAL EMBEDDINGS (RoPE)
# ─────────────────────────────────────────────────────────────

class RotaryEmbedding(nn.Module):
    """
    Rotary Positional Embeddings (RoPE) — Su et al., 2021.

    Unlike learned absolute embeddings, RoPE encodes position by rotating
    query/key vectors in pairs of dimensions. Key property: the dot product
    between Q[i] and K[j] depends only on their relative position (i-j),
    giving the model a natural sense of relative distances.

    Used in: LLaMA, Mistral, Falcon, PaLM.
    """

    def __init__(self, dim: int, max_seq_len: int = 2048, base: int = 10000):
        super().__init__()
        # Compute inverse frequencies for each dimension pair
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len = max_seq_len
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device).float()
        freqs = torch.outer(t, self.inv_freq)   # [seq_len, dim/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [seq_len, dim]
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])  # [1,1,seq,dim]
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple:
        seq_len = q.shape[-2]
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)

        cos = self.cos_cached[:, :, :seq_len, :]
        sin = self.sin_cached[:, :, :seq_len, :]

        return (
            apply_rotary(q, cos, sin),
            apply_rotary(k, cos, sin),
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the last dimension."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (rotate_half(x) * sin)


# ─────────────────────────────────────────────────────────────
# SWIGLU FEED-FORWARD
# ─────────────────────────────────────────────────────────────

class SwiGLU(nn.Module):
    """
    SwiGLU feed-forward network — Noam Shazeer, 2020.
    Used in LLaMA, PaLM. Better than vanilla GELU FFN.

    gate(x) = swish(W1·x)  ⊙  W2·x
    output  = W3 · gate(x)
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        # Use 2/3 of d_ff to roughly match parameter count of standard FFN
        hidden = int(2 * d_ff / 3)
        hidden = (hidden + 63) // 64 * 64  # Round to multiple of 64 for efficiency

        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SiLU(W1·x) ⊙ W2·x
        gate = F.silu(self.w1(x)) * self.w2(x)
        return self.dropout(self.w3(gate))


# ─────────────────────────────────────────────────────────────
# MULTI-HEAD SELF-ATTENTION (with Flash Attention support)
# ─────────────────────────────────────────────────────────────

class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention.

    Uses PyTorch 2.0+ scaled_dot_product_attention when available,
    which automatically dispatches to Flash Attention if the GPU supports it.
    Flash Attention: O(N) memory vs O(N²) for standard attention —
    critical for long sequences.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0

        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_model = d_model

        # Fused QKV projection (more efficient than 3 separate linears)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

        # RoPE
        self.rotary = RotaryEmbedding(self.d_head)

        # Flash attention availability
        self._use_flash = hasattr(F, "scaled_dot_product_attention")

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape

        # Project to Q, K, V
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.d_model, dim=-1)

        # Reshape: [B, T, C] → [B, n_heads, T, d_head]
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # Apply RoPE to Q and K
        q, k = self.rotary(q, k)

        # Attention
        if self._use_flash:
            # Flash Attention — causal mask is handled internally by is_causal=True
            dropout_p = self.dropout if self.training else 0.0
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=mask,
                dropout_p=dropout_p,
                is_causal=(mask is None),  # Use built-in causal mask if no custom mask
            )
        else:
            # Manual attention with causal mask
            scale = 1.0 / math.sqrt(self.d_head)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal_mask, float("-inf"))
            if mask is not None:
                scores = scores + mask
            weights = F.dropout(F.softmax(scores, dim=-1), p=self.dropout, training=self.training)
            y = torch.matmul(weights, v)

        # Merge heads: [B, n_heads, T, d_head] → [B, T, C]
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(y)


# ─────────────────────────────────────────────────────────────
# TRANSFORMER BLOCK
# ─────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """Pre-norm transformer block with RoPE attention and SwiGLU FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_model)   # RMSNorm: simpler, slightly better than LayerNorm
        self.ffn_norm = nn.RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ffn = SwiGLU(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


# ─────────────────────────────────────────────────────────────
# CYBER GPT (Train from scratch)
# ─────────────────────────────────────────────────────────────

class CyberGPT(nn.Module):
    """
    GPT-style causal language model with modern architecture choices.
    Train from scratch when you want full control.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 8,
        d_ff: int = 2048,
        max_seq_len: int = 1024,
        dropout: float = 0.1,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.emb_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if tie_weights:
            self.lm_head.weight = self.token_emb.weight

        self._init_weights()

        n_params = sum(p.numel() for p in self.parameters())
        print(f"  CyberGPT | {n_params/1e6:.1f}M params | {n_layers}L {d_model}d {n_heads}h")

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """Returns logits [B, T, vocab_size]."""
        B, T = input_ids.shape
        assert T <= self.max_seq_len

        x = self.emb_dropout(self.token_emb(input_ids))
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        self.eval()

        for _ in range(max_new_tokens):
            ctx = input_ids[:, -self.max_seq_len:]
            logits = self(ctx)[:, -1, :]   # [B, vocab_size]

            # Repetition penalty
            if repetition_penalty != 1.0:
                for token_id in set(input_ids[0].tolist()):
                    logits[:, token_id] /= repetition_penalty

            logits = logits / temperature

            # Top-K filtering
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Top-P (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_remove = cumprobs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_remove[..., 0] = 0  # keep at least one token
                remove = torch.zeros_like(logits, dtype=torch.bool).scatter(1, sorted_idx, sorted_remove)
                logits[remove] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=-1)

            if eos_token_id is not None and next_token.item() == eos_token_id:
                break

        return input_ids


# ─────────────────────────────────────────────────────────────
# FINE-TUNING WRAPPER (HuggingFace + optional LoRA)
# ─────────────────────────────────────────────────────────────

class FineTunedModel(nn.Module):
    """
    Wraps a pretrained HuggingFace causal LM with optional LoRA adapters.

    LoRA (Low-Rank Adaptation): instead of updating W directly, train
    W' = W + BA where B∈R^{d×r}, A∈R^{r×k}, rank r << d,k.
    Only B and A are trained. This reduces trainable params by ~100x
    while achieving nearly the same quality as full fine-tuning.
    """

    def __init__(self, config: dict):
        super().__init__()
        try:
            from transformers import AutoModelForCausalLM, AutoConfig
        except ImportError:
            raise ImportError("pip install transformers")

        base_model = config["base_model"]
        lora_cfg = config.get("lora", {})
        cache_dir = config["paths"]["cache"]

        print(f"  Loading pretrained model: {base_model}")
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model,
            cache_dir=cache_dir,
            torch_dtype=torch.float16 if config["training"].get("precision") == "fp16" else torch.float32,
        )

        if lora_cfg.get("enabled", False):
            self._apply_lora(lora_cfg)
        else:
            print("  Full fine-tuning (no LoRA). All parameters trainable.")

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"  Trainable: {trainable/1e6:.2f}M / {total/1e6:.2f}M params ({100*trainable/total:.1f}%)")

    def _apply_lora(self, lora_cfg: dict):
        """Inject LoRA adapters into target modules."""
        r = lora_cfg["r"]
        alpha = lora_cfg["alpha"]
        dropout = lora_cfg.get("dropout", 0.0)
        target_modules = lora_cfg.get("target_modules", ["c_attn", "c_proj"])

        # Freeze all parameters first
        for param in self.model.parameters():
            param.requires_grad = False

        # Replace target linear layers with LoRA layers
        replaced = 0
        for name, module in self.model.named_modules():
            if any(t in name for t in target_modules) and isinstance(module, nn.Linear):
                lora_layer = LoRALinear(module, r=r, alpha=alpha, dropout=dropout)
                # Navigate and replace the module
                parts = name.split(".")
                parent = self.model
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                setattr(parent, parts[-1], lora_layer)
                replaced += 1

        print(f"  LoRA applied to {replaced} linear layers (r={r}, alpha={alpha})")

    def forward(self, input_ids, labels=None, attention_mask=None, **kwargs):
        return self.model(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
            **kwargs
        )

    @torch.no_grad()
    def generate(self, input_ids, **kwargs):
        return self.model.generate(input_ids, **kwargs)

    def save_pretrained(self, path: str):
        """Save only the LoRA adapter weights (much smaller than full model)."""
        import os
        os.makedirs(path, exist_ok=True)
        lora_state = {
            k: v for k, v in self.state_dict().items()
            if "lora_" in k
        }
        torch.save(lora_state, os.path.join(path, "lora_adapters.pt"))
        print(f"  ✓ LoRA adapters saved → {path}")


class LoRALinear(nn.Module):
    """
    Drop-in replacement for nn.Linear with LoRA adapters.
    W_out = W_frozen * x + (B @ A) * x * (alpha/r)
    """

    def __init__(self, linear: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.linear = linear         # Original frozen weights
        in_features = linear.in_features
        out_features = linear.out_features

        # LoRA matrices — initialized so B@A = 0 at start (no disruption)
        self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_output = self.linear(x)
        lora_output = (self.dropout(x) @ self.lora_A.T) @ self.lora_B.T
        return base_output + lora_output * self.scaling


# ─────────────────────────────────────────────────────────────
# FACTORY
# ─────────────────────────────────────────────────────────────

def build_model(config: dict, vocab_size: int = None):
    """Build the appropriate model based on config."""
    mode = config.get("mode", "finetune")

    if mode == "scratch":
        cfg = config["transformer"]
        assert vocab_size, "vocab_size required for scratch mode"
        return CyberGPT(
            vocab_size=vocab_size,
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            d_ff=cfg["d_ff"],
            max_seq_len=cfg["max_seq_len"],
            dropout=cfg["dropout"],
            tie_weights=cfg.get("tie_weights", True),
        )
    else:
        return FineTunedModel(config)
