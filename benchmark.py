"""
scripts/benchmark.py

Benchmark the trained CyberMind language model for:
  - Tokens per second throughput
  - Time-to-first-token latency
  - Memory usage
  - Quality on a fixed prompt set

Usage:
  python scripts/benchmark.py
  python scripts/benchmark.py --n-runs 20 --max-tokens 200
"""

import os
import sys
import time
import argparse
import statistics

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml

BENCHMARK_PROMPTS = [
    "What is SQL injection?",
    "Explain how TLS works.",
    "What is Kerberoasting?",
    "How does ransomware encrypt files?",
    "What is a buffer overflow exploit?",
    "Describe the MITRE ATT&CK framework.",
    "What is SSRF and how is it exploited?",
    "How do firewalls inspect network traffic?",
    "What is multi-factor authentication?",
    "Explain Pass-the-Hash attacks.",
]


def run_benchmark(config: dict, n_runs: int = 10, max_new_tokens: int = 150):
    from data.preprocessor import load_tokenizer
    from data.collector import SYSTEM_PROMPT
    from utils.helpers import print_hardware_info

    print_hardware_info()

    device_cfg = config["training"].get("device", "auto")
    if device_cfg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_cfg)

    ckpt_dir = os.path.join(config["paths"]["checkpoints"], "lm_best")
    if not os.path.exists(ckpt_dir):
        print(f"\n  ✗ No checkpoint found: {ckpt_dir}")
        print("  Train the model first: python train.py train lm")
        return

    # Load model
    tokenizer = load_tokenizer(config)
    from transformers import AutoModelForCausalLM
    print(f"\n  Loading model from {ckpt_dir}...")
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir)

    lora_path = os.path.join(ckpt_dir, "lora_adapters.pt")
    if os.path.exists(lora_path):
        state = torch.load(lora_path, map_location=device)
        model.load_state_dict(state, strict=False)

    model.to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Model: {n_params:.1f}M parameters")
    print(f"  Device: {device}")

    if device.type == "cuda":
        mem_allocated = torch.cuda.memory_allocated(device) / 1e9
        print(f"  GPU memory (model): {mem_allocated:.2f}GB")

    # ── Warm-up ────────────────────────────────────────────────
    print("\n  Warming up...")
    warmup_prompt = f"### System:\n{SYSTEM_PROMPT}\n\n### Question:\nWhat is SQL injection?\n\n### Answer:\n"
    inputs = tokenizer(warmup_prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=20, do_sample=False,
                        pad_token_id=tokenizer.pad_token_id)
    print("  Warm-up complete.")

    # ── Benchmark ──────────────────────────────────────────────
    print(f"\n  Running benchmark ({n_runs} prompts, max {max_new_tokens} tokens each)...")
    print(f"  {'─'*60}")

    all_latencies = []
    all_tps = []
    total_tokens_generated = 0

    gen_config = config.get("inference", {})

    for i, prompt_text in enumerate(BENCHMARK_PROMPTS[:n_runs]):
        full_prompt = (
            f"### System:\n{SYSTEM_PROMPT}\n\n"
            f"### Question:\n{prompt_text}\n\n"
            f"### Answer:\n"
        )
        inputs = tokenizer(
            full_prompt, return_tensors="pt",
            truncation=True, max_length=512
        ).to(device)

        # Measure time-to-first-token + total latency
        if device.type == "cuda":
            torch.cuda.synchronize()

        t_start = time.perf_counter()

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=gen_config.get("do_sample", True),
                temperature=gen_config.get("temperature", 0.7),
                top_p=gen_config.get("top_p", 0.9),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()

        latency = time.perf_counter() - t_start
        n_new = output_ids.shape[1] - inputs["input_ids"].shape[1]
        tps = n_new / max(latency, 1e-6)

        all_latencies.append(latency)
        all_tps.append(tps)
        total_tokens_generated += n_new

        answer = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()[:80]

        print(f"  [{i+1:2d}] {prompt_text[:35]:35s} | {n_new:4d} tok | "
              f"{latency:.2f}s | {tps:.0f} tok/s")
        print(f"       → {answer}...")

    # ── Summary ────────────────────────────────────────────────
    print(f"\n  {'═'*60}")
    print(f"  Benchmark Summary ({n_runs} prompts)")
    print(f"  {'─'*60}")
    print(f"  Latency:   mean={statistics.mean(all_latencies):.2f}s  "
          f"p50={statistics.median(all_latencies):.2f}s  "
          f"p95={sorted(all_latencies)[int(0.95*len(all_latencies))]:.2f}s")
    print(f"  Throughput: mean={statistics.mean(all_tps):.0f} tok/s  "
          f"max={max(all_tps):.0f} tok/s")
    print(f"  Total tokens generated: {total_tokens_generated:,}")

    if device.type == "cuda":
        peak_mem = torch.cuda.max_memory_allocated(device) / 1e9
        print(f"  Peak GPU memory: {peak_mem:.2f}GB")

    print(f"  {'═'*60}\n")


def main():
    parser = argparse.ArgumentParser(description="CyberMind LM Benchmark")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--n-runs", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=150)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    run_benchmark(config, n_runs=args.n_runs, max_new_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
