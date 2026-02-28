#!/usr/bin/env bash
# scripts/setup.sh
# One-shot setup script for CyberMind development environment.
# Run from the cybermodel/ directory:
#   chmod +x scripts/setup.sh && ./scripts/setup.sh

set -euo pipefail

echo ""
echo "══════════════════════════════════════════════"
echo "  CyberMind — Environment Setup"
echo "══════════════════════════════════════════════"
echo ""

# ── Python version check ──────────────────────────────────────
PYTHON=$(python3 --version 2>&1 | awk '{print $2}')
MAJOR=$(echo $PYTHON | cut -d. -f1)
MINOR=$(echo $PYTHON | cut -d. -f2)

if [ "$MAJOR" -lt 3 ] || [ "$MINOR" -lt 10 ]; then
    echo "  ✗ Python 3.10+ required (found $PYTHON)"
    exit 1
fi
echo "  ✓ Python $PYTHON"

# ── Virtual environment ───────────────────────────────────────
if [ ! -d "venv" ]; then
    echo "  Creating virtual environment..."
    python3 -m venv venv
fi
source venv/bin/activate
echo "  ✓ Virtual environment activated"

# ── Install dependencies ──────────────────────────────────────
echo "  Installing dependencies..."
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
echo "  ✓ Dependencies installed"

# ── GPU check ─────────────────────────────────────────────────
echo ""
python3 -c "
import torch
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f'  ✓ GPU {i}: {p.name} ({p.total_memory/1e9:.1f}GB)')
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print('  ✓ Apple Silicon MPS available')
else:
    print('  ⚠ No GPU detected — training will be slow on CPU')
    print('    Consider Google Colab (free T4) or Lambda Labs for GPU access.')
"

# ── Create directory structure ────────────────────────────────
echo ""
echo "  Creating directories..."
mkdir -p data/raw data/processed checkpoints logs outputs .cache
echo "  ✓ Directories created"

# ── Check for API keys ────────────────────────────────────────
echo ""
echo "  Optional API keys (set as environment variables for higher rate limits):"
if [ -z "${NVD_API_KEY:-}" ]; then
    echo "  ⚠ NVD_API_KEY not set — NVD collection limited to 5 req/30s"
    echo "    Get free key at: https://nvd.nist.gov/developers/request-an-api-key"
else
    echo "  ✓ NVD_API_KEY set"
fi

if [ -z "${SE_API_KEY:-}" ]; then
    echo "  ⚠ SE_API_KEY not set — StackExchange limited to 300 req/day"
    echo "    Get free key at: https://stackapps.com/apps/oauth/register"
else
    echo "  ✓ SE_API_KEY set"
fi

echo ""
echo "══════════════════════════════════════════════"
echo "  Setup complete! Next steps:"
echo ""
echo "    python train.py collect        # Download training data"
echo "    python train.py preprocess     # Tokenize and prepare data"
echo "    python train.py train          # Train both models"
echo "    python chat.py                 # Start the chat interface"
echo "    python evaluate.py             # Run full evaluation suite"
echo ""
echo "  Monitor training:"
echo "    tensorboard --logdir logs/"
echo "══════════════════════════════════════════════"
echo ""
