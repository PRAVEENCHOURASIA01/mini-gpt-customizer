from dataclasses import dataclass
from typing import Dict, Tuple
from minigpt.data import DatasetStats
from minigpt.model import GPTConfig
from minigpt.train import TrainConfig

@dataclass
class AutoConfigDecision:
    dataset_tier: str
    reasoning: str
    vocab_size: int
    gpt_config: GPTConfig
    train_config: TrainConfig

def autoconfigure_pipeline(stats: DatasetStats) -> AutoConfigDecision:
    char_count = stats.total_characters

    if char_count < 200_000:
        tier = "micro"
        vocab_size = 512
        gpt_cfg = GPTConfig(
            vocab_size=vocab_size,
            max_seq_len=128,
            d_model=128,
            n_heads=4,
            n_layers=3,
            dropout=0.1,
        )
        train_cfg = TrainConfig(
            batch_size=8,
            gradient_accumulation_steps=1,
            learning_rate=5e-4,
            min_learning_rate=5e-5,
            warmup_steps=20,
            max_steps=200,
            weight_decay=0.01,
            grad_clip=1.0,
            eval_interval=40,
            eval_steps=10,
            save_interval=200,
        )
        reason = (
            f"Dataset is micro ({char_count:,} characters). Sized model to ~1M parameters with "
            "128 context length and 200 steps to prevent catastrophic memorization."
        )

    elif char_count < 2_000_000:
        tier = "small"
        vocab_size = 1024
        gpt_cfg = GPTConfig(
            vocab_size=vocab_size,
            max_seq_len=256,
            d_model=256,
            n_heads=4,
            n_layers=6,
            dropout=0.1,
        )
        train_cfg = TrainConfig(
            batch_size=16,
            gradient_accumulation_steps=2,
            learning_rate=3e-4,
            min_learning_rate=3e-5,
            warmup_steps=50,
            max_steps=500,
            weight_decay=0.01,
            grad_clip=1.0,
            eval_interval=50,
            eval_steps=15,
            save_interval=500,
        )
        reason = (
            f"Dataset is small ({char_count:,} characters). Sized model to ~5M-10M parameters with "
            "256 context length and 500 steps (effective batch size 32 via gradient accumulation)."
        )

    else:
        tier = "base"
        vocab_size = 2048
        gpt_cfg = GPTConfig(
            vocab_size=vocab_size,
            max_seq_len=256,
            d_model=384,
            n_heads=6,
            n_layers=8,
            dropout=0.1,
        )
        train_cfg = TrainConfig(
            batch_size=16,
            gradient_accumulation_steps=2,
            learning_rate=3e-4,
            min_learning_rate=3e-5,
            warmup_steps=100,
            max_steps=1000,
            weight_decay=0.01,
            grad_clip=1.0,
            eval_interval=100,
            eval_steps=20,
            save_interval=1000,
        )
        reason = (
            f"Dataset is substantial ({char_count:,} characters). Sized model to ~15M-25M parameters with "
            "256 context length and 1,000 steps with cosine decay."
        )

    return AutoConfigDecision(
        dataset_tier=tier,
        reasoning=reason,
        vocab_size=vocab_size,
        gpt_config=gpt_cfg,
        train_config=train_cfg,
    )
