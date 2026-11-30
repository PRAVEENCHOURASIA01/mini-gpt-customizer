import math
from dataclasses import dataclass
from typing import Dict, List, Optional
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from minigpt.model import MiniGPT
from minigpt.train import TextDataset

@dataclass
class EvalResult:
    loss: float
    perplexity: float
    total_tokens: int
    top_losses: List[Dict[str, float]]

def evaluate_model(
    model: MiniGPT,
    dataset: TextDataset,
    batch_size: int = 16,
    device: Optional[torch.device] = None,
) -> EvalResult:
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    total_tokens = 0
    token_losses: List[float] = []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _, _ = model(x)
            vocab_size = logits.shape[-1]
            loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1), reduction="none")
            total_loss += loss.sum().item()
            num_tokens = y.numel()
            total_tokens += num_tokens
            if len(token_losses) < 1000:
                token_losses.extend(loss.tolist()[: 1000 - len(token_losses)])

    avg_loss = total_loss / max(1, total_tokens)
    perplexity = math.exp(min(avg_loss, 100.0))

    sorted_losses = sorted(token_losses, reverse=True)[:5]
    top_losses = [{"rank": float(i + 1), "loss": round(val, 4)} for i, val in enumerate(sorted_losses)]

    return EvalResult(
        loss=avg_loss,
        perplexity=perplexity,
        total_tokens=total_tokens,
        top_losses=top_losses,
    )
