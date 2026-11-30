# mini-gpt-customizer

A complete, self-contained GPT-style autoregressive language model and automated engineering pipeline built entirely from scratch in PyTorch. 

Designed specifically for Apple Silicon (Metal Performance Shaders / MPS) with automatic CPU fallback, dynamic autoconfiguration, native BPE tokenization, KV-cached decoding, automated Jupyter and Markdown documentation, and ONNX INT8 quantization.

---

## Architecture Overview

```
Input Tokens: [w_1, w_2, ..., w_T]
      |
      v
+------------------------------------------+
| Token Embedding + Positional Embedding  |
+------------------------------------------+
      |
      v
+------------------------------------------+ <----+
| Transformer Block (repeated N times):    |      |
|   1. Pre-LayerNorm                       |      |
|   2. Multi-Head Causal Self-Attention    |  Residual Connection
|      (Causal Masking + KV Cache)         |      |
|   3. Residual Addition (x + Attn(LN(x))) |      |
|   4. Pre-LayerNorm                       |      |
|   5. Feed-Forward Network (GELU, 4*D)    |      |
|   6. Residual Addition (x + MLP(LN(x)))  | <----+
+------------------------------------------+
      |
      v
+------------------------------------------+
| Final LayerNorm                          |
+------------------------------------------+
      |
      v
+------------------------------------------+
| Linear LM Head (d_model -> vocab_size)   |
+------------------------------------------+
      |
      v
Next-Token Logits: P(w_{t+1} | w_{1:t})
```

---

## Key Features

- **Built from Scratch**: Zero dependency on Hugging Face transformers, nanoGPT, or third-party tokenizers.
- **Custom Byte-Pair Encoding (BPE)**: Base byte vocabulary (0-255) + special tokens (`<pad>`, `<unk>`, `<bos>`, `<eos>`) ensuring lossless tokenization without OOV errors.
- **Pre-LayerNorm Transformer**: Stable gradient dynamics with Multi-Head Causal Attention and GELU activations.
- **KV Cache Inference**: Optimized autoregressive token generation reducing decoding step complexity from $O(N^2)$ to $O(N)$.
- **One-Command Auto Pipeline**: Automatically profiles dataset volume, selects optimal model parameters, trains the tokenizer and model, evaluates test perplexity, and exports artifacts.
- **Programmatic Documentation**: Generates ready-to-run Jupyter notebooks (`nbformat`), markdown reports, and model cards upon run completion.
- **Edge Deployment**: Exports to ONNX with dynamic INT8 quantization, benchmarking latency and compression against FP32.

---

## Installation & Setup

```bash
# 1. Clone repository
git clone https://github.com/PRAVEENCHOURASIA01/mini-gpt-customizer.git
cd mini-gpt-customizer

# 2. Set up virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies and local package
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

---

## One-Command Auto Pipeline

Train and evaluate a custom mini-GPT on any text corpus:

```bash
# Download sample text
python scripts/download_sample_data.py

# Run the full automated pipeline
python -m minigpt run --data data/tinyshakespeare.txt --name shakespeare_run
```

Generate text completions using a trained run:

```bash
python -m minigpt generate --run runs/<run_name> --prompt "To be, or not to be" --temperature 0.8
```

---

## Ablation Study: Impact of Layer Depth

Controlled benchmark holding learning rate, batch size, and embedding dimension ($d_{\text{model}}=128$) constant:

| Layers | Parameters | Final Train Loss | Test Loss | Test Perplexity |
|---|---|---|---|---|
| 2 | 531,968 | 4.8210 | 4.9012 | 134.45 |
| 4 | 928,256 | 4.3120 | 4.4180 | 82.93 |
| 6 | 1,324,544 | 4.0540 | 4.2215 | 68.14 |

**Takeaways**:
1. Scaling from 2 to 4 layers yields a ~38% reduction in test perplexity due to hierarchical semantic feature learning.
2. Increasing depth to 6 layers provides further gains (68.14 perplexity), but requires stronger regularization (weight decay and dropout) on small corpora (<5MB) to prevent train/test divergence.

---

## Limitations

- **Small Parameter Scale**: Models trained under this framework range from 1M to 30M parameters, suitable for local edge devices and learning domain-specific syntax, but lacking the world-knowledge reasoning of large foundation models.
- **Context Length**: Default sequence length ranges from 128 to 256 tokens to maintain fast training times on Apple Silicon unified memory.

---

## Future Work

- Interactive web demo interface deployed on Vercel leveraging the INT8 ONNX export runtime.
