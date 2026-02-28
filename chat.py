"""
chat.py — CyberMind Interactive Chat Entry Point

Usage:
  python chat.py              # Start interactive session
  python chat.py --rag        # Enable RAG (retrieval-augmented generation)
  python chat.py --temp 0.9   # Set generation temperature
"""

import os
import sys
import argparse
import yaml


def main():
    parser = argparse.ArgumentParser(description="CyberMind Interactive Chat")
    parser.add_argument("--config", default="configs/config.yaml",
                        help="Path to config file")
    parser.add_argument("--rag", action="store_true",
                        help="Enable Retrieval-Augmented Generation")
    parser.add_argument("--temp", type=float, default=None,
                        help="Override generation temperature (0.1 - 2.0)")
    parser.add_argument("--mode", choices=["dense", "bm25"], default="bm25",
                        help="RAG retrieval mode (requires --rag)")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"Error: Config not found: {args.config}")
        print("Make sure you're running from the cybermodel/ directory.")
        sys.exit(1)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Override temperature if specified
    if args.temp is not None:
        config["inference"]["temperature"] = args.temp
        print(f"Temperature set to {args.temp}")

    # Wire RAG if requested
    if args.rag:
        from utils.rag import RAGPipeline
        rag = RAGPipeline(mode=args.mode, top_k=2)
        rag.build_index(config["data"]["raw_dir"])
        config["_rag"] = rag
        print(f"RAG enabled ({args.mode}) | index: {rag.get_index_size():,} docs")

    from interface.chat import run_chat
    run_chat(config)


if __name__ == "__main__":
    main()
