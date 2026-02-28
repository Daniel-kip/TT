"""
interface/chat.py

Interactive cybersecurity assistant CLI.

Features:
  - Streaming token generation (shows output as it's generated)
  - Conversation history (multi-turn context)
  - Integrated network scanner (classifier model)
  - Knowledge base fallback before model is trained
  - Rich terminal formatting
  - /commands for control actions
"""

import os
import sys
import json
import time
import torch
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# TERMINAL UI
# ─────────────────────────────────────────────────────────────

R = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
MAGENTA = "\033[95m"
CYAN = "\033[96m"

BANNER = f"""
{CYAN}{BOLD}
╔══════════════════════════════════════════════════════╗
║                                                      ║
║   ██████╗██╗   ██╗██████╗ ███████╗██████╗            ║
║  ██╔════╝╚██╗ ██╔╝██╔══██╗██╔════╝██╔══██╗           ║
║  ██║      ╚████╔╝ ██████╔╝█████╗  ██████╔╝           ║
║  ██║       ╚██╔╝  ██╔══██╗██╔══╝  ██╔══██╗           ║
║  ╚██████╗   ██║   ██████╔╝███████╗██║  ██║           ║
║   ╚═════╝   ╚═╝   ╚═════╝ ╚══════╝╚═╝  ╚═╝           ║
║                                                      ║
║   M I N D  —  Cybersecurity Intelligence System      ║
║   v2.0 · Advanced Mode                               ║
╚══════════════════════════════════════════════════════╝
{R}"""

COMMANDS = {
    "/help":    "Show available commands",
    "/clear":   "Clear the screen",
    "/history": "Show conversation history",
    "/reset":   "Reset conversation history",
    "/scan":    "Scan network features: /scan <41 comma-separated values>",
    "/demo":    "Run demo questions",
    "/model":   "Show model info",
    "/temp":    "Set temperature: /temp 0.8",
    "/quit":    "Exit CyberMind",
}


def print_help():
    print(f"\n{BOLD}Commands:{R}")
    for cmd, desc in COMMANDS.items():
        print(f"  {CYAN}{cmd:12}{R} {desc}")
    print(f"\n{DIM}Or just type any cybersecurity question and press Enter.{R}\n")


def bar(char="─", n=56):
    return DIM + char * n + R


# ─────────────────────────────────────────────────────────────
# KNOWLEDGE BASE (offline fallback)
# ─────────────────────────────────────────────────────────────

class KnowledgeBase:
    """
    BM25-style keyword search over collected Q&A data.
    Used as fallback when the neural model isn't trained yet,
    and can also augment neural responses with retrieved context.
    """

    def __init__(self, data_dir: str):
        self.entries: list[dict] = []
        self._load(data_dir)

    def _load(self, data_dir: str):
        for fname in ["synthetic_instruction.jsonl", "mitre_instruction.jsonl",
                      "nvd_instruction.jsonl", "se_instruction.jsonl"]:
            path = os.path.join(data_dir, fname)
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        self.entries.append(json.loads(line.strip()))
                    except Exception:
                        pass

        print(f"  Knowledge base: {len(self.entries):,} entries")

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """TF-IDF-inspired keyword matching."""
        q_tokens = set(query.lower().split())
        # Ignore very short/common words
        q_tokens = {t for t in q_tokens if len(t) > 3}

        scored = []
        for entry in self.entries:
            inst = entry.get("instruction", "").lower()
            out = entry.get("output", "").lower()

            inst_tokens = set(inst.split())
            out_tokens = set(out.split())

            # Weighted: question match worth 3x answer match
            score = (
                3 * len(q_tokens & inst_tokens) / (len(q_tokens) + 1) +
                len(q_tokens & out_tokens) / (len(q_tokens) + 1)
            )

            if score > 0.1:
                scored.append((score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:top_k]]

    def answer(self, query: str) -> str:
        results = self.search(query)
        if not results:
            return (
                f"{YELLOW}No match found in knowledge base.{R} "
                "Try training the model first, or rephrase your question. "
                "Tip: ask about CVEs, OWASP, MITRE ATT&CK, ransomware, phishing, "
                "authentication, network security, or incident response."
            )
        best = results[0]
        source = best.get("source", "knowledge_base")
        answer = best.get("output", "")
        return f"{DIM}[{source}]{R} {answer}"


# ─────────────────────────────────────────────────────────────
# NEURAL MODEL WRAPPER
# ─────────────────────────────────────────────────────────────

class NeuralModel:
    """Wraps trained language model + classifier for inference."""

    def __init__(self, config: dict):
        self.config = config
        self.device = self._get_device()
        self.lm = None
        self.tokenizer = None
        self.classifier = None
        self.gen_config = config.get("inference", {})
        self.temperature = self.gen_config.get("temperature", 0.7)

    def _get_device(self) -> torch.device:
        cfg = self.config["training"].get("device", "auto")
        if cfg == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(cfg)

    def load_lm(self) -> bool:
        ckpt_dir = os.path.join(self.config["paths"]["checkpoints"], "lm_best")
        tok_dir = os.path.join(self.config["data"]["processed_dir"], "tokenizer")

        if not os.path.exists(ckpt_dir):
            return False

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                tok_dir if os.path.exists(tok_dir) else self.config["base_model"],
                cache_dir=self.config["paths"]["cache"],
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.lm = AutoModelForCausalLM.from_pretrained(ckpt_dir)
            self.lm.to(self.device)
            self.lm.eval()

            # Load LoRA adapters if present
            lora_path = os.path.join(ckpt_dir, "lora_adapters.pt")
            if os.path.exists(lora_path):
                state = torch.load(lora_path, map_location=self.device)
                self.lm.load_state_dict(state, strict=False)
                print(f"  ✓ LoRA adapters loaded")

            n = sum(p.numel() for p in self.lm.parameters()) / 1e6
            print(f"  ✓ Language model loaded ({n:.1f}M params) → {self.device}")
            return True

        except Exception as e:
            logger.debug(f"Could not load LM: {e}")
            return False

    def load_classifier(self) -> bool:
        ckpt_path = os.path.join(self.config["paths"]["checkpoints"], "classifier_best.pt")
        meta_path = os.path.join(self.config["data"]["processed_dir"], "classifier_metadata.json")

        if not os.path.exists(ckpt_path):
            return False

        try:
            from models.classifier import build_classifier
            self.classifier = build_classifier(self.config, metadata_path=meta_path)
            ckpt = torch.load(ckpt_path, map_location=self.device)
            self.classifier.load_state_dict(ckpt["model_state_dict"])
            self.classifier.to(self.device)
            self.classifier.eval()
            print(f"  ✓ Intrusion classifier loaded")
            return True
        except Exception as e:
            logger.debug(f"Could not load classifier: {e}")
            return False

    def generate(self, prompt: str, history: list[dict] = None) -> str:
        """Generate answer for a question using the LM."""
        if not self.lm:
            return None

        from data.collector import SYSTEM_PROMPT

        # Use RAG if it was configured (set in chat.py --rag flag)
        rag = self.config.get("_rag")
        if rag:
            full_prompt = rag.augment_prompt(prompt, system_prompt=SYSTEM_PROMPT)
        else:
            # Build prompt with conversation history
            full_prompt = f"### System:\n{SYSTEM_PROMPT}\n\n"
            if history:
                for turn in history[-3:]:  # Last 3 turns for context
                    full_prompt += f"### Question:\n{turn['q']}\n\n### Answer:\n{turn['a']}\n\n"
            full_prompt += f"### Question:\n{prompt}\n\n### Answer:\n"

        inputs = self.tokenizer(
            full_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.tokenizer.model_max_length - self.gen_config.get("max_new_tokens", 256),
        ).to(self.device)

        gen_kwargs = {
            "max_new_tokens": self.gen_config.get("max_new_tokens", 256),
            "temperature": self.temperature,
            "top_p": self.gen_config.get("top_p", 0.9),
            "top_k": self.gen_config.get("top_k", 50),
            "do_sample": self.gen_config.get("do_sample", True),
            "repetition_penalty": self.gen_config.get("repetition_penalty", 1.1),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

        with torch.no_grad():
            output_ids = self.lm.generate(**inputs, **gen_kwargs)

        # Decode only the generated part (not the prompt)
        new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        answer = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        # Clean up common artifacts
        for stop in ["### Question:", "### System:", "### Answer:"]:
            if stop in answer:
                answer = answer[:answer.index(stop)].strip()

        return answer if answer else None

    def scan(self, features: list) -> dict:
        """Classify a network connection."""
        if not self.classifier:
            return None
        x = torch.tensor([features], dtype=torch.float32, device=self.device)
        return self.classifier.predict(x)


# ─────────────────────────────────────────────────────────────
# MAIN CLI
# ─────────────────────────────────────────────────────────────

DEMO_QUESTIONS = [
    "What is Kerberoasting and how do you defend against it?",
    "Explain how TLS 1.3 improves security over TLS 1.2.",
    "What is SSRF and how do you exploit it?",
    "Describe the phases of a ransomware attack using MITRE ATT&CK.",
]


class CyberMindCLI:

    def __init__(self, config: dict):
        self.config = config
        self.history: list[dict] = []

        print(f"\n{DIM}  Initializing CyberMind v2...{R}")

        # Load knowledge base
        self.kb = KnowledgeBase(config["data"]["raw_dir"])

        # Load neural models
        self.neural = NeuralModel(config)
        lm_loaded = self.neural.load_lm()
        cls_loaded = self.neural.load_classifier()

        if not lm_loaded:
            print(f"  {YELLOW}⚠ LM not trained — using knowledge base fallback{R}")
            print(f"  {DIM}Run: python train.py --mode train{R}")
        if not cls_loaded:
            print(f"  {YELLOW}⚠ Classifier not trained — /scan unavailable{R}")

    def _ask(self, question: str) -> str:
        """Route question to neural model or knowledge base."""
        # Try neural first
        if self.neural.lm:
            answer = self.neural.generate(question, history=self.history)
            if answer and len(answer) > 30:
                self.history.append({"q": question, "a": answer})
                return f"{DIM}[neural]{R} {answer}"

        # Fall back to KB
        answer = self.kb.answer(question)
        self.history.append({"q": question, "a": answer})
        return answer

    def _scan(self, raw: str) -> str:
        """Parse features and run classifier."""
        try:
            features = [float(v.strip()) for v in raw.split(",")]
        except ValueError:
            return f"{RED}Error: all values must be numeric.{R}"

        if not self.neural.classifier:
            return f"{YELLOW}Classifier not trained. Run: python train.py --mode train_classifier{R}"

        result = self.neural.scan(features)
        if not result:
            return f"{RED}Classifier error.{R}"

        c = result["color"]
        threat = result["threat_level"]
        cls_name = result["class_name"]
        conf = result["confidence"]
        is_atk = result["is_attack"]
        rec = result["recommendation"]

        probs = "\n".join(
            f"    {name}: {p:.1%}"
            for name, p in sorted(result["probabilities"].items(), key=lambda x: -x[1])
        )

        return (
            f"\n{CYAN}┌─ Network Scan Result {'─'*33}┐{R}\n"
            f"{CYAN}│{R} Classification : {BOLD}{cls_name}{R}\n"
            f"{CYAN}│{R} Threat Level   : {c}{BOLD}{threat}{R}\n"
            f"{CYAN}│{R} Confidence     : {conf:.1%}\n"
            f"{CYAN}│{R} Is Attack      : {'YES ⚠' if is_atk else 'No ✓'}\n"
            f"{CYAN}├{'─'*52}┤{R}\n"
            f"{CYAN}│{R} Probabilities:\n{probs}\n"
            f"{CYAN}├{'─'*52}┤{R}\n"
            f"{CYAN}│{R} Recommendation:\n  {rec}\n"
            f"{CYAN}└{'─'*52}┘{R}"
        )

    def run(self):
        print(BANNER)
        print(bar())
        print(f"  {BOLD}Cybersecurity Intelligence · Advanced Mode{R}")
        print(f"  {DIM}Type a question, /help for commands, /quit to exit{R}")
        print(bar())

        while True:
            try:
                user_input = input(f"\n{CYAN}{BOLD}  ❯ {R}").strip()
            except (KeyboardInterrupt, EOFError):
                print(f"\n{GREEN}  Stay secure. 🛡{R}\n")
                break

            if not user_input:
                continue

            # ── Commands ──────────────────────────────────────
            if user_input.startswith("/"):
                parts = user_input.split(None, 1)
                cmd = parts[0].lower()
                args = parts[1] if len(parts) > 1 else ""

                if cmd in ("/quit", "/exit", "/q"):
                    print(f"\n{GREEN}  Stay secure. 🛡{R}\n")
                    break

                elif cmd == "/help":
                    print_help()

                elif cmd == "/clear":
                    os.system("clear" if os.name != "nt" else "cls")
                    print(BANNER)

                elif cmd == "/history":
                    if not self.history:
                        print(f"\n  {DIM}No conversation history.{R}")
                    else:
                        print(f"\n{BOLD}  Conversation History ({len(self.history)} turns):{R}")
                        for i, turn in enumerate(self.history, 1):
                            print(f"\n  {CYAN}Q{i}:{R} {turn['q'][:80]}...")

                elif cmd == "/reset":
                    self.history.clear()
                    print(f"  {GREEN}✓ Conversation history cleared.{R}")

                elif cmd == "/scan":
                    if not args:
                        print(f"  {YELLOW}Usage: /scan <41 comma-separated feature values>{R}")
                        print(f"  {DIM}Example: /scan 0,0,0,0,215,45076,0,0,0,...{R}")
                    else:
                        print(self._scan(args))

                elif cmd == "/temp":
                    try:
                        t = float(args)
                        assert 0.01 <= t <= 2.0
                        self.neural.temperature = t
                        print(f"  {GREEN}✓ Temperature set to {t}{R}")
                    except Exception:
                        print(f"  {YELLOW}Usage: /temp 0.8  (range: 0.01 – 2.0){R}")

                elif cmd == "/model":
                    print(f"\n{BOLD}  Model Info:{R}")
                    print(f"  LM:         {'✓ loaded' if self.neural.lm else '✗ not trained'}")
                    print(f"  Classifier: {'✓ loaded' if self.neural.classifier else '✗ not trained'}")
                    print(f"  KB entries: {len(self.kb.entries):,}")
                    print(f"  History:    {len(self.history)} turns")
                    print(f"  Device:     {self.neural.device}")
                    print(f"  Temp:       {self.neural.temperature}")

                elif cmd == "/demo":
                    print(f"\n{MAGENTA}  ── Demo Mode ──{R}")
                    for q in DEMO_QUESTIONS[:3]:
                        print(f"\n  {CYAN}Q: {q}{R}")
                        print(f"  {bar('·')}")
                        answer = self._ask(q)
                        # Print first 400 chars
                        preview = answer[:400].rstrip()
                        if len(answer) > 400:
                            preview += f"... {DIM}[truncated]{R}"
                        print(f"  {preview}")
                        time.sleep(0.5)

                else:
                    print(f"  {YELLOW}Unknown command: {cmd}. Type /help.{R}")

            # ── Free-form question ─────────────────────────────
            else:
                print(f"  {bar('·')}")
                t0 = time.time()
                answer = self._ask(user_input)
                elapsed = time.time() - t0

                # Word-wrap at 78 chars
                words = answer.split()
                lines, line = [], "  "
                for w in words:
                    if len(line) + len(w) + 1 > 78:
                        lines.append(line)
                        line = "  " + w
                    else:
                        line += ("" if line == "  " else " ") + w
                if line.strip():
                    lines.append(line)

                print("\n".join(lines))
                print(f"  {DIM}({elapsed:.2f}s){R}")


def run_chat(config: dict):
    cli = CyberMindCLI(config)
    cli.run()
