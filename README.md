# mini-gpt-customizer

A custom GPT-style autoregressive language model and automated engineering pipeline built from scratch in PyTorch.

## Features
- Custom BPE Tokenizer built from scratch with vocabulary saving and loading.
- Causal Self-Attention, Multi-Head Attention, Pre-LayerNorm Transformer Blocks, and Key-Value (KV) cache for fast inference.
- Automated end-to-end pipeline: data profiling, autoconfiguration, tokenizer training, transformer training, evaluation, automated notebook generation, report generation, and ONNX INT8 export.
- Native Apple Silicon (MPS) acceleration with automatic CPU fallback.

## Quick Start
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Running the Auto Pipeline
```bash
python -m minigpt run --data data/sample.txt --name my_run
```

## Future Work
- Interactive web demo interface deployment on Vercel connecting to the ONNX export runtime.
