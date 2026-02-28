# CyberMind v2 — Cybersecurity AI System

A production-grade cybersecurity intelligence system built on neural networks.
Supports both fine-tuning pretrained LLMs and training transformers from scratch.

---

## Architecture

```
cybermodel2/
├── configs/config.yaml          # All hyperparameters + model settings
├── data/
│   ├── collector.py             # NVD CVEs, MITRE ATT&CK, Stack Exchange, synthetic Q&A
│   ├── preprocessor.py          # BPE tokenization, instruction-tuning format, NSL-KDD pipeline
│   └── dataset.py               # PyTorch Dataset classes
├── models/
│   ├── transformer.py           # CyberGPT (from scratch) + FineTunedModel (HuggingFace + LoRA)
│   └── classifier.py            # MLP intrusion detection classifier
├── training/
│   └── trainer.py               # LMTrainer (mixed precision, grad accum) + ClassifierTrainer (F1 metrics)
├── interface/
│   └── chat.py                  # Interactive CLI with history, streaming, /commands
└── train.py                     # Main entry point
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Collect cybersecurity data
python train.py collect

# 2. Preprocess + tokenize
python train.py preprocess

# 3a. Fine-tune GPT-2 on cybersecurity data (fast, ~30min on GPU)
python train.py train lm

# 3b. Train the intrusion detection classifier
python train.py train classifier

# 4. Chat
python train.py chat
```

---

## Model Modes

Configured in `configs/config.yaml`:

### Fine-tuning (recommended)
```yaml
base_model: "gpt2"        # or gpt2-medium, mistralai/Mistral-7B-v0.1, etc.
mode: "finetune"
lora:
  enabled: true           # Only train ~1% of parameters
  r: 16
  alpha: 32
```

### From Scratch
```yaml
mode: "scratch"
transformer:
  d_model: 512
  n_heads: 8
  n_layers: 8
```

---

## Architecture Details

### CyberGPT (scratch mode)
- **RoPE** (Rotary Positional Embeddings) — relative position encoding used in LLaMA/Mistral
- **SwiGLU** feed-forward — outperforms GELU, used in PaLM/LLaMA
- **Flash Attention** — via `F.scaled_dot_product_attention` (PyTorch 2.0+)
- **RMSNorm** — simpler and slightly better than LayerNorm
- **Weight tying** between embedding and LM head

### LoRA Fine-tuning
Injects low-rank adapter matrices (B·A, rank r) into attention projections.
Only ~1% of parameters are trained — full fine-tuning quality at fraction of cost.
After training, only adapter weights (~MB) need to be saved and distributed.

### CyberClassifier
- Residual MLP blocks (skip connections for gradient flow)
- Batch normalization + GELU activations
- Class-weighted loss (compensates for NSL-KDD imbalance)
- Label smoothing (prevents overconfident predictions)
- Per-class F1 tracking (accuracy alone is misleading on imbalanced data)

---

## Data Sources

| Source | Type | Records |
|--------|------|---------|
| NIST NVD | CVE vulnerabilities | ~5,000+ |
| MITRE ATT&CK | Attack techniques + mitigations | ~1,400 |
| Stack Exchange Security | Community Q&A | ~10,000+ |
| Synthetic (curated) | Expert-verified Q&A | 12 |
| NSL-KDD | Network intrusion (tabular) | ~125,000 |

Set `NVD_API_KEY` env var for higher NVD rate limits (50 req/30s vs 5 req/30s).
Set `SE_API_KEY` for higher Stack Exchange limits.

---

## Training Tips

**For GPT-2 fine-tuning on consumer GPU (8GB VRAM):**
```yaml
training:
  batch_size: 4
  gradient_accumulation_steps: 8   # effective batch = 32
  precision: "fp16"
```

**For larger model (Mistral-7B) with quantization:**
```bash
pip install bitsandbytes accelerate
```
Then set `base_model: "mistralai/Mistral-7B-v0.1"` and reduce batch size to 1.

**Monitoring training:**
```bash
tensorboard --logdir logs/
```

---

## Extending the System

**Add more data:**
Edit `data/collector.py` — add a new collector class following the generator pattern.

**Try a different base model:**
Change `base_model` in config to any HuggingFace causal LM.
The LoRA `target_modules` may need updating for non-GPT-2 architectures.

**Evaluate answer quality:**
```bash
pip install evaluate rouge-score
# Add ROUGE/BLEU scoring to training/trainer.py evaluate() method
```

**Add RAG (Retrieval-Augmented Generation):**
- Embed all Q&A pairs with a sentence transformer
- At inference, retrieve the top-K most relevant Q&A pairs
- Append them to the prompt as context before the question
- This dramatically improves factual accuracy on CVEs/techniques

**Production deployment:**
- Export with `torch.compile()` for faster inference
- Quantize to 4-bit with bitsandbytes for reduced memory
- Wrap in FastAPI for REST API access
- Use vLLM for high-throughput batched inference
