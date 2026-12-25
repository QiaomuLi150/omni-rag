#!/usr/bin/env bash
# Create (or update) the document-parsing environment next to the project: .venv-docparse.
# Needs network access (PyPI, the PyTorch CPU index) and, on first use, Hugging Face for Docling's
# models.  Nothing is installed into the serving environment, and the worker hides the GPUs.
#   scripts/setup_docparse.sh [python3]
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${1:-python3}"
"$PYTHON" -m venv .venv-docparse
.venv-docparse/bin/python -m pip install -q --upgrade pip
.venv-docparse/bin/pip install -q torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.venv-docparse/bin/pip install -q -r requirements-docparse.txt
echo "Document-parsing environment ready: $(pwd)/.venv-docparse"
echo "The first Docling run downloads its models; try:  MMR_TEST_DOCPARSE=1 python -m pytest tests/test_external_parsers.py -k real"
