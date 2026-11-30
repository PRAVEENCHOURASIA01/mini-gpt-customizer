import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from minigpt.model import MiniGPT, GPTConfig

@dataclass
class TrainConfig:
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_steps: int = 100
    max_steps: int = 1000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_steps: int = 20
    save_interval: int = 500
    seed: int = 42

class TextDataset(Dataset):
    def __init__(self, token_ids: List[int], seq_len: int) -> None:
        self.seq_len = seq_len
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.num_samples = max(0, (len(self.data) - 1) // seq_len)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        end = start + self.seq_len
        x = self.data[start:end]
        y = self.data[start + 1 : end + 1]
        return x, y

def get_lr_multiplier(step: int, warmup_steps: int, max_steps: int, min_ratio: float) -> float:
    if step < warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine_decay

def configure_optimizers(model: MiniGPT, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay_params: List[torch.nn.Parameter] = []
    nodecay_params: List[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)
    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(optim_groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)

def save_checkpoint(
    path: str,
    model: MiniGPT,
    optimizer: torch.optim.Optimizer,
    step: int,
    loss: float,
    config: GPTConfig,
    train_config: TrainConfig,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "step": step,
        "loss": loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config.__dict__,
        "train_config": train_config.__dict__,
    }
    torch.save(state, path)

def load_checkpoint(
    path: str,
    device: torch.device,
) -> Tuple[MiniGPT, torch.optim.Optimizer, int, float, GPTConfig, TrainConfig]:
    state = torch.load(path, map_location=device)
    config = GPTConfig(**state["config"])
    train_config = TrainConfig(**state["train_config"])
    model = MiniGPT(config).to(device)
    model.load_state_dict(state["model_state_dict"])
    optimizer = configure_optimizers(model, train_config.learning_rate, train_config.weight_decay)
    optimizer.load_state_dict(state["optimizer_state_dict"])
    step = state["step"]
    loss = state["loss"]
    return model, optimizer, step, loss, config, train_config

def evaluate_loss(model: MiniGPT, dataloader: DataLoader, device: torch.device, max_batches: int) -> float:
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for i, (x, y) in enumerate(dataloader):
            if i >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            _, loss, _ = model(x, targets=y)
            total_loss += loss.item()
            count += 1
    model.train()
    return total_loss / max(1, count)

class Trainer:
    def __init__(
        self,
        model: MiniGPT,
        train_dataset: Dataset,
        val_dataset: Dataset,
        train_config: TrainConfig,
        run_dir: str,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config = train_config
        self.run_dir = run_dir
        self.device = device
        self.optimizer = configure_optimizers(self.model, self.config.learning_rate, self.config.weight_decay)
        self.min_ratio = self.config.min_learning_rate / self.config.learning_rate
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: get_lr_multiplier(
                step, self.config.warmup_steps, self.config.max_steps, self.min_ratio
            ),
        )
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=True,
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            drop_last=False,
        )

    def train(self) -> Dict[str, List[float]]:
        self.model.train()
        history: Dict[str, List[float]] = {"step": [], "train_loss": [], "val_loss": [], "lr": []}
        step = 0
        running_loss = 0.0
        data_iter = iter(self.train_loader)

        while step < self.config.max_steps:
            self.optimizer.zero_grad()
            accum_loss = 0.0

            for _ in range(self.config.gradient_accumulation_steps):
                try:
                    x, y = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.train_loader)
                    x, y = next(data_iter)

                x, y = x.to(self.device), y.to(self.device)
                _, loss, _ = self.model(x, targets=y)
                loss = loss / self.config.gradient_accumulation_steps
                loss.backward()
                accum_loss += loss.item()

            if self.config.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)

            self.optimizer.step()
            self.scheduler.step()
            step += 1
            running_loss += accum_loss

            if step % self.config.eval_interval == 0 or step == self.config.max_steps:
                val_loss = evaluate_loss(self.model, self.val_loader, self.device, self.config.eval_steps)
                current_lr = self.scheduler.get_last_lr()[0]
                avg_train_loss = running_loss / self.config.eval_interval if step % self.config.eval_interval == 0 else running_loss
                running_loss = 0.0

                history["step"].append(step)
                history["train_loss"].append(avg_train_loss)
                history["val_loss"].append(val_loss)
                history["lr"].append(current_lr)

            if step % self.config.save_interval == 0 or step == self.config.max_steps:
                ckpt_path = os.path.join(self.run_dir, "checkpoints", f"checkpoint_step_{step}.pt")
                save_checkpoint(
                    ckpt_path,
                    self.model,
                    self.optimizer,
                    step,
                    history["train_loss"][-1] if history["train_loss"] else 0.0,
                    self.model.config,
                    self.config,
                )

        return history
