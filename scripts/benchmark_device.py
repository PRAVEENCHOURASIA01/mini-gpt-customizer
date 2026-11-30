import os
import sys
import time
import torch
import torch.nn as nn

def select_device():
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")

class BenchmarkTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, seq_len):
        super().__init__()
        self.seq_len = seq_len
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x):
        batch_size, seq_len = x.shape
        pos = torch.arange(0, seq_len, device=x.device).unsqueeze(0)
        h = self.token_embedding(x) + self.position_embedding(pos)
        mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=x.device), diagonal=1)
        h = self.encoder(h, mask=mask, is_causal=True)
        return self.head(h)

def run_benchmark(device, precision, batch_size, seq_len, d_model, n_heads, n_layers, vocab_size, steps):
    dtype = torch.float16 if precision == "fp16" else torch.float32
    model = BenchmarkTransformer(vocab_size, d_model, n_heads, n_layers, seq_len).to(device)
    if precision == "fp16" and device.type != "cpu":
        model = model.to(dtype)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    inputs = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

    for _ in range(5):
        optimizer.zero_grad()
        logits = model(inputs)
        loss = loss_fn(logits.view(-1, vocab_size), targets.view(-1))
        loss.backward()
        optimizer.step()

    if device.type == "mps":
        torch.mps.synchronize()

    start_time = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad()
        logits = model(inputs)
        loss = loss_fn(logits.view(-1, vocab_size), targets.view(-1))
        loss.backward()
        optimizer.step()

    if device.type == "mps":
        torch.mps.synchronize()

    elapsed = time.perf_counter() - start_time
    tokens_per_second = (steps * batch_size * seq_len) / elapsed
    return param_count, tokens_per_second

def main():
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    device = select_device()
    print("Detected device:", device.type)
    configs = [
        {"name": "tiny_5m", "d_model": 256, "n_heads": 4, "n_layers": 6, "seq_len": 256, "batch_size": 16},
        {"name": "small_15m", "d_model": 384, "n_heads": 6, "n_layers": 8, "seq_len": 256, "batch_size": 16},
        {"name": "base_25m", "d_model": 512, "n_heads": 8, "n_layers": 8, "seq_len": 256, "batch_size": 16},
    ]
    vocab_size = 4096
    steps = 20

    print("Benchmarking FP32 precision:")
    for cfg in configs:
        params, tps = run_benchmark(
            device=device,
            precision="fp32",
            batch_size=cfg["batch_size"],
            seq_len=cfg["seq_len"],
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            vocab_size=vocab_size,
            steps=steps,
        )
        print(f"[{cfg['name']}] Parameters: {params:,} | Throughput: {tps:,.1f} tokens/sec")

    if device.type == "mps":
        print("\nBenchmarking FP16 precision on MPS:")
        for cfg in configs:
            try:
                params, tps = run_benchmark(
                    device=device,
                    precision="fp16",
                    batch_size=cfg["batch_size"],
                    seq_len=cfg["seq_len"],
                    d_model=cfg["d_model"],
                    n_heads=cfg["n_heads"],
                    n_layers=cfg["n_layers"],
                    vocab_size=vocab_size,
                    steps=steps,
                )
                print(f"[{cfg['name']} - FP16] Parameters: {params:,} | Throughput: {tps:,.1f} tokens/sec")
            except Exception as e:
                print(f"[{cfg['name']} - FP16] Failed: {e}")

if __name__ == "__main__":
    main()
