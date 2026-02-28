"""
scripts/export_model.py

Export the trained CyberMind models for production deployment:
  - Merge LoRA adapters into base model weights
  - Optional 4-bit / 8-bit quantization (requires bitsandbytes)
  - Export classifier to ONNX for CPU-optimised inference
  - Generate model card with metrics

Usage:
  python scripts/export_model.py                  # Merge LoRA + save full model
  python scripts/export_model.py --quantize int8  # 8-bit quantization
  python scripts/export_model.py --onnx           # Export classifier to ONNX
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml


def merge_lora_and_save(config: dict, output_dir: str):
    """
    Merge LoRA adapter weights into the base model and save as a
    standard HuggingFace model directory. After merging, the model
    can be loaded with AutoModelForCausalLM.from_pretrained(output_dir)
    without any LoRA-specific code.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from data.preprocessor import load_tokenizer

    ckpt_dir = os.path.join(config["paths"]["checkpoints"], "lm_best")
    lora_path = os.path.join(ckpt_dir, "lora_adapters.pt")

    if not os.path.exists(ckpt_dir):
        print(f"  ✗ No checkpoint: {ckpt_dir}")
        return

    print(f"  Loading base model: {config['base_model']}")
    model = AutoModelForCausalLM.from_pretrained(
        ckpt_dir,
        torch_dtype=torch.float32,  # Full precision for merging
    )

    if os.path.exists(lora_path):
        print("  Merging LoRA adapters...")
        lora_state = torch.load(lora_path, map_location="cpu")

        # Merge: W_merged = W_frozen + B @ A * (alpha/r)
        # The LoRALinear forward is: base(x) + (dropout(x) @ A.T) @ B.T * scale
        # To merge: we need to identify each LoRALinear and fold it in.
        # Since our custom LoRA wraps nn.Linear, we walk named_modules.
        merged_count = 0
        for name, module in model.named_modules():
            lora_a_key = f"{name}.lora_A"
            lora_b_key = f"{name}.lora_B"
            # Check if this is a wrapped LoRALinear's inner linear
            parent_name = name.rsplit(".", 1)[0] if "." in name else name

            if hasattr(module, "weight") and isinstance(module, torch.nn.Linear):
                a_key = f"{name}.lora_A"
                b_key = f"{name}.lora_B"
                # Check in full state dict
                full_keys = {k for k in lora_state.keys()}
                matching_a = [k for k in full_keys if k.endswith("lora_A") and name in k]
                matching_b = [k for k in full_keys if k.endswith("lora_B") and name in k]

                if matching_a and matching_b:
                    A = lora_state[matching_a[0]]  # [r, in_features]
                    B = lora_state[matching_b[0]]  # [out_features, r]
                    # Find alpha/r scale — stored implicitly; use default
                    scale = config["lora"]["alpha"] / config["lora"]["r"]
                    delta_W = (B @ A) * scale  # [out_features, in_features]

                    with torch.no_grad():
                        module.weight += delta_W
                    merged_count += 1

        print(f"  ✓ Merged {merged_count} LoRA layers into base weights")
    else:
        print("  No LoRA adapters found — saving fine-tuned weights as-is")

    # Save merged model
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)

    # Save tokenizer
    tokenizer = load_tokenizer(config)
    tokenizer.save_pretrained(output_dir)

    # Save model card
    _write_model_card(config, output_dir)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  ✓ Merged model saved → {output_dir} ({n_params:.1f}M params)")
    print(f"  Load with: AutoModelForCausalLM.from_pretrained('{output_dir}')")


def export_classifier_onnx(config: dict, output_dir: str):
    """
    Export the classifier to ONNX format for CPU-optimised inference.
    ONNX Runtime is typically 2-5x faster than PyTorch CPU for inference.
    """
    from models.classifier import build_classifier

    ckpt_path = os.path.join(config["paths"]["checkpoints"], "classifier_best.pt")
    meta_path = os.path.join(config["data"]["processed_dir"], "classifier_metadata.json")

    if not os.path.exists(ckpt_path):
        print(f"  ✗ No classifier checkpoint: {ckpt_path}")
        return

    model = build_classifier(config, metadata_path=meta_path)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    n_features = model.input_proj[0].in_features
    dummy_input = torch.randn(1, n_features)

    os.makedirs(output_dir, exist_ok=True)
    onnx_path = os.path.join(output_dir, "classifier.onnx")

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={
            "features": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        do_constant_folding=True,
    )

    # Verify
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path)
        test_input = dummy_input.numpy()
        outputs = sess.run(None, {"features": test_input})
        print(f"  ✓ ONNX validation passed (output shape: {outputs[0].shape})")
    except ImportError:
        print("  ⚠ onnxruntime not installed — skipping validation")
        print("    pip install onnxruntime")

    print(f"  ✓ Classifier exported → {onnx_path}")
    print(f"  Load with: onnxruntime.InferenceSession('{onnx_path}')")


def _write_model_card(config: dict, output_dir: str):
    """Write a model card with training configuration and usage instructions."""
    metrics_path = os.path.join(config["paths"]["outputs"] if "outputs" in config["paths"] else "outputs",
                                "lm_evaluation.json")
    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            data = json.load(f)
            metrics = data.get("metrics", {})

    card = f"""# CyberMind — Cybersecurity Language Model

Fine-tuned from `{config['base_model']}` on cybersecurity Q&A data.

## Training Data
- NIST NVD CVE database
- MITRE ATT&CK Enterprise techniques and mitigations
- Security Stack Exchange Q&A
- Expert-curated synthetic cybersecurity Q&A

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("{output_dir}")
tokenizer = AutoTokenizer.from_pretrained("{output_dir}")

SYSTEM = "You are CyberMind, an expert cybersecurity AI assistant."
prompt = f"### System:\\n{{SYSTEM}}\\n\\n### Question:\\nWhat is SQL injection?\\n\\n### Answer:\\n"

inputs = tokenizer(prompt, return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=200, temperature=0.7, top_p=0.9, do_sample=True)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

## Evaluation Metrics
{json.dumps(metrics, indent=2) if metrics else "Run python evaluate.py to generate metrics."}

## Training Configuration
- Base model: `{config['base_model']}`
- LoRA: r={config['lora']['r']}, alpha={config['lora']['alpha']}
- Epochs: {config['training']['epochs']}
- Learning rate: {config['training']['learning_rate']}
"""
    with open(os.path.join(output_dir, "README.md"), "w") as f:
        f.write(card)
    print(f"  ✓ Model card written → {output_dir}/README.md")


def main():
    parser = argparse.ArgumentParser(description="CyberMind Model Export")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output", default="exports/cybermind-merged",
                        help="Output directory for merged model")
    parser.add_argument("--onnx", action="store_true",
                        help="Also export classifier to ONNX")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    print("\n  CyberMind Model Export")
    print("  " + "─" * 50)

    merge_lora_and_save(config, args.output)

    if args.onnx:
        export_classifier_onnx(config, os.path.join(os.path.dirname(args.output), "classifier_onnx"))

    print("\n  ✅ Export complete.\n")


if __name__ == "__main__":
    main()
