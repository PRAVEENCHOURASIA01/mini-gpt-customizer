import pytest
import torch
from minigpt.model import GPTConfig, MiniGPT

def test_model_output_shape():
    config = GPTConfig(vocab_size=100, max_seq_len=64, d_model=64, n_heads=4, n_layers=2)
    model = MiniGPT(config)
    batch_size = 2
    seq_len = 16
    x = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    logits, loss, _ = model(x)
    assert logits.shape == (batch_size, seq_len, config.vocab_size)
    assert loss is None

def test_loss_computation():
    config = GPTConfig(vocab_size=100, max_seq_len=64, d_model=64, n_heads=4, n_layers=2)
    model = MiniGPT(config)
    batch_size = 2
    seq_len = 16
    x = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    y = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    logits, loss, _ = model(x, targets=y)
    assert loss is not None
    assert loss.item() > 0.0

def test_causal_mask_prevents_future_leakage():
    config = GPTConfig(vocab_size=100, max_seq_len=64, d_model=64, n_heads=2, n_layers=2, dropout=0.0)
    model = MiniGPT(config)
    model.eval()
    x1 = torch.tensor([[10, 20, 30, 40]])
    x2 = torch.tensor([[10, 20, 30, 99]])
    with torch.no_grad():
        logits1, _, _ = model(x1)
        logits2, _, _ = model(x2)
    assert torch.allclose(logits1[:, :3, :], logits2[:, :3, :], atol=1e-5)

def test_kv_cache_equivalence():
    config = GPTConfig(vocab_size=100, max_seq_len=64, d_model=64, n_heads=2, n_layers=2, dropout=0.0)
    model = MiniGPT(config)
    model.eval()

    prefix = torch.tensor([[10, 20, 30]])
    next_token = torch.tensor([[40]])
    full_input = torch.tensor([[10, 20, 30, 40]])

    with torch.no_grad():
        full_logits, _, _ = model(full_input)
        prefix_logits, _, caches = model(prefix, use_cache=True)
        cached_logits, _, _ = model(next_token, kv_caches=caches, use_cache=True)

    assert torch.allclose(full_logits[:, 3:4, :], cached_logits, atol=1e-4)
