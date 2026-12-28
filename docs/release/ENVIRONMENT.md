# Environment & Python Runtime Specification

## 1. Runtime Python Environment

The primary Python runtime for this project is Python 3.12 (specifically tested with 3.12.3).
Create an isolated virtual environment (for example `.venv`) and install the dependencies from the repository files:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### Environment Decoupling
No active configuration file or launch script requires the original author's machine paths. Use `requirements-dev.txt` (or `requirements-cpu.lock`) for CPU-only development and testing, `requirements-serving.txt` for GPU vLLM serving, and `requirements-docparse.txt` for the optional CPU document-parsing worker.

## 2. Dependencies & Core Stack

All required packages can be installed into any fresh virtual environment via:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
pip install -r requirements-dev.txt
```

### Core Verified Versions
- **Python**: `3.12.3`
- **PyTorch**: `2.13.0+cu130` (CUDA 13.0 / Driver 580.126.20)
- **Transformers**: `5.16.1`
- **Sentence-Transformers**: `6.0.1` (`all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L4-v2`)
- **FAISS**: `faiss-cpu 1.15.0`
- **Qdrant Client**: `1.19.0`
- **Streamlit**: `1.63.0`
- **Faster-Whisper**: `1.2.1`
- **PyPDF / PyMuPDF**: `pypdf 6.16.2`, `pymupdf 1.28.2`
- **Pytesseract / Pillow**: `pytesseract 0.3.13`, `pillow 12.3.0`
- **ImageIO-FFmpeg**: `0.6.0`
- **Scikit-Learn**: `1.8.0`

## 3. Hardware & GPU Placement Strategy

The physical compute server houses **8 × NVIDIA A100-SXM4-80GB GPUs**.
- Prior to executing GPU workloads, inspect available memory using `nvidia-smi`.
- By convention in this environment, GPUs 2, 4, 6, and 7 are designated for development/testing when idle.
- GPU workloads should specify target hardware explicitly, e.g.:
  ```bash
  export CUDA_VISIBLE_DEVICES=2
  ```
