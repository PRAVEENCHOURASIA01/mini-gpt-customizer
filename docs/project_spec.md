# Project Specification: mini-gpt-customizer

## Problem Statement
Building a generative pre-trained transformer (GPT) language model from scratch requires deep understanding of tokenization, autoregressive attention, multi-head transformer blocks, causal masking, training dynamics, loss scaling, inference caching, and deployment optimization. Standard workflows often rely heavily on high-level libraries (such as Hugging Face Transformers) which obscure low-level tensor operations. This project delivers an end-to-end, self-contained generative language modeling pipeline built directly on raw PyTorch tensors, paired with an automated pipeline (`python -m minigpt run`) that adapts model capacity, context window, and optimization parameters dynamically based on arbitrary input text datasets.

## Scope and Boundaries
- Model Family: Decoder-only autoregressive transformer (GPT architecture).
- Components Built from Scratch:
  - Custom Byte-Pair Encoding (BPE) tokenizer with special token handling and vocabulary persistence.
  - Multi-Head Causal Self-Attention with causal masking and Key-Value (KV) caching for inference.
  - Transformer block stack featuring Pre-LayerNorm, residual connections, and Position-wise Feed-Forward Networks (GELU activations).
  - Training harness featuring AdamW, cosine learning rate schedule with linear warmup, gradient clipping, gradient accumulation, and checkpoint management.
  - Autoconfiguration engine matching parameter count and context size to raw dataset size.
  - Automated reporting generating both programmatic Jupyter notebooks and Markdown model cards.
  - Model compression and export via ONNX INT8 quantization with latency and memory benchmarking.
- Explicit Non-Goals:
  - No external transformer libraries (no Hugging Face, no nanoGPT imports).
  - No web UI or cloud serving layer within core scope.
  - No CUDA-specific kernel dependencies (strictly Apple Silicon MPS and CPU fallback).

## Target Dataset Profile
- Input format: Plaintext file (`.txt`) or a directory containing multiple `.txt` files.
- Dataset size range: 1 MB to 50 MB of raw natural language text.
- Token vocabulary target: 512 to 8,192 tokens, scaled according to dataset volume.
- Train / Validation / Test split: 90% / 5% / 5% by character/token count with strict partition isolation.

## Target Compute Budget and Hardware Profile
- Target Hardware: Apple Silicon Mac (M-series, unified memory architecture).
- Compute Device: Metal Performance Shaders (`mps`) with automatic fallback to `cpu`.
- Fallback Environment Variable: `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- Model Parameter Scale: 10M to 30M parameters for standard runs, scalable down to 1M-5M for fast iteration and small datasets.
- Training Time Target: 20 to 90 minutes per full run on Apple Silicon GPU.
- Precision Strategy: Default to FP32 for numerical stability on MPS operations; FP16 evaluated via device benchmark before toggling.

## Key Evaluation Metrics
- Cross-Entropy Loss: Training and validation loss computed per token.
- Perplexity (PPL): Exponentiated cross-entropy loss evaluated on the isolated test partition (`exp(loss)`).
- Throughput: Training tokens processed per second (tok/s).
- Inference Latency: Milliseconds per generated token (prefill vs. autoregressive decode with and without KV cache).
- Model Footprint: Uncompressed FP32 parameters vs. INT8 quantized ONNX artifact size in megabytes.

## Engineering Risks and Mitigation
- Risk 1: MPS Kernel Incompatibilities or Silent Fallbacks.
  - Mitigation: Guarantee `PYTORCH_ENABLE_MPS_FALLBACK=1`, avoid unsupported operator shapes, test device selection priority (`mps` -> `cpu`), and enforce unit test validation on both backends.
- Risk 2: Overfitting on Small Corpus.
  - Mitigation: Integrated autoconfig module scales layer count, embedding dimensions, and context lengths proportionally to dataset token volume.
- Risk 3: Autoregressive Information Leakage.
  - Mitigation: Rigorous lower-triangular causal attention masking verified by targeted pytest unit tests inspecting backpropagated gradients from future time steps.
- Risk 4: Memory Spikes on Shared Unified Memory.
  - Mitigation: Gradient accumulation to enable smaller micro-batch sizes, combined with garbage collection and explicit tensor release during validation steps.
