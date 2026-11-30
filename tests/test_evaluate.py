import math
import pytest
import torch
from minigpt.evaluate import evaluate_model
from minigpt.model import GPTConfig, MiniGPT
from minigpt.train import TextDataset

def test_evaluate_model_metrics():
    config = GPTConfig(vocab_size=20, max_seq_len=8, d_model=16, n_heads=2, n_layers=2)
    model = MiniGPT(config)
    tokens = list(range(20)) * 5
    dataset = TextDataset(tokens, seq_len=8)

    result = evaluate_model(model, dataset, batch_size=2, device=torch.device("cpu"))
    assert result.total_tokens > 0
    assert result.loss > 0.0
    assert result.perplexity == pytest.approx(math.exp(result.loss), rel=1e-4)
    assert len(result.top_losses) <= 5
