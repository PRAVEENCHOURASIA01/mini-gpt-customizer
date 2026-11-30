from typing import List, Optional
import torch
import torch.nn.functional as F
from minigpt.model import MiniGPT
from minigpt.tokenizer import BPETokenizer

def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits, dim=-1).item())

    scaled_logits = logits / temperature

    if top_k is not None and top_k > 0:
        k = min(top_k, scaled_logits.size(-1))
        values, _ = torch.topk(scaled_logits, k)
        min_value = values[-1]
        scaled_logits = torch.where(
            scaled_logits < min_value,
            torch.tensor(float("-inf"), device=scaled_logits.device),
            scaled_logits,
        )

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
        sorted_indices_to_remove[0] = False
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        scaled_logits[indices_to_remove] = float("-inf")

    probs = F.softmax(scaled_logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return int(next_token.item())

def generate(
    model: MiniGPT,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    top_p: Optional[float] = 0.9,
    use_cache: bool = True,
    device: Optional[torch.device] = None,
) -> str:
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not token_ids:
        token_ids = [tokenizer.bos_id]

    idx = torch.tensor([token_ids], dtype=torch.long, device=device)
    kv_caches = None

    with torch.no_grad():
        if use_cache:
            logits, _, kv_caches = model(idx, use_cache=True)
            last_logits = logits[0, -1, :]
            next_token = sample_next_token(last_logits, temperature, top_k, top_p)
            token_ids.append(next_token)

            for _ in range(max_new_tokens - 1):
                if next_token == tokenizer.eos_id:
                    break
                next_input = torch.tensor([[next_token]], dtype=torch.long, device=device)
                logits, _, kv_caches = model(next_input, kv_caches=kv_caches, use_cache=True)
                last_logits = logits[0, -1, :]
                next_token = sample_next_token(last_logits, temperature, top_k, top_p)
                token_ids.append(next_token)
        else:
            for _ in range(max_new_tokens):
                curr_idx = idx[:, -model.config.max_seq_len :]
                logits, _, _ = model(curr_idx, use_cache=False)
                last_logits = logits[0, -1, :]
                next_token = sample_next_token(last_logits, temperature, top_k, top_p)
                if next_token == tokenizer.eos_id:
                    break
                token_ids.append(next_token)
                idx = torch.tensor([token_ids], dtype=torch.long, device=device)

    return tokenizer.decode(token_ids)
