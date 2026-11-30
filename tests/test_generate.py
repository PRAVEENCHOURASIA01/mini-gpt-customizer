import pytest
import torch
from minigpt.generate import generate, sample_next_token
from minigpt.model import GPTConfig, MiniGPT
from minigpt.tokenizer import BPETokenizer

def test_greedy_sampling_deterministic():
    logits = torch.tensor([1.0, 5.0, 2.0, 0.5])
    token = sample_next_token(logits, temperature=0.0)
    assert token == 1

def test_top_k_sampling_bounds():
    logits = torch.tensor([10.0, 9.0, 8.0, 1.0, 0.0])
    token = sample_next_token(logits, temperature=1.0, top_k=2)
    assert token in [0, 1]

def test_top_p_sampling_bounds():
    logits = torch.tensor([10.0, 5.0, -10.0, -20.0])
    token = sample_next_token(logits, temperature=1.0, top_p=0.9)
    assert token in [0, 1]

def test_generate_string_output():
    config = GPTConfig(vocab_size=260, max_seq_len=32, d_model=32, n_heads=2, n_layers=2)
    model = MiniGPT(config)
    tokenizer = BPETokenizer()
    prompt = "Hello"
    output_cached = generate(model, tokenizer, prompt=prompt, max_new_tokens=10, use_cache=True, device=torch.device("cpu"))
    output_uncached = generate(model, tokenizer, prompt=prompt, max_new_tokens=10, use_cache=False, device=torch.device("cpu"))
    assert isinstance(output_cached, str)
    assert isinstance(output_uncached, str)
    assert output_cached.startswith("Hello")
    assert output_uncached.startswith("Hello")
