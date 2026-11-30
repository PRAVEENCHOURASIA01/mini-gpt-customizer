import pytest
import torch
from minigpt.model import GPTConfig, MiniGPT
from minigpt.train import (
    TextDataset,
    TrainConfig,
    Trainer,
    get_lr_multiplier,
    load_checkpoint,
    save_checkpoint,
)

def test_dataset_item_shapes():
    seq_len = 16
    tokens = list(range(100))
    dataset = TextDataset(tokens, seq_len=seq_len)
    assert len(dataset) == (100 - 1) // seq_len
    x, y = dataset[0]
    assert x.shape == (seq_len,)
    assert y.shape == (seq_len,)
    assert torch.equal(x[1:], y[:-1])

def test_lr_scheduler_warmup_and_cosine():
    warmup_steps = 10
    max_steps = 100
    min_ratio = 0.1
    mult_step0 = get_lr_multiplier(0, warmup_steps, max_steps, min_ratio)
    assert mult_step0 == 0.0
    mult_warmup = get_lr_multiplier(warmup_steps, warmup_steps, max_steps, min_ratio)
    assert pytest.approx(mult_warmup, 1e-4) == 1.0
    mult_end = get_lr_multiplier(max_steps, warmup_steps, max_steps, min_ratio)
    assert pytest.approx(mult_end, 1e-4) == min_ratio

def test_checkpoint_round_trip(tmp_path):
    device = torch.device("cpu")
    config = GPTConfig(vocab_size=50, max_seq_len=16, d_model=32, n_heads=2, n_layers=2)
    train_config = TrainConfig(batch_size=2, max_steps=10)
    model = MiniGPT(config)
    from minigpt.train import configure_optimizers
    optimizer = configure_optimizers(model, train_config.learning_rate, train_config.weight_decay)

    ckpt_path = str(tmp_path / "checkpoint.pt")
    save_checkpoint(ckpt_path, model, optimizer, step=5, loss=2.34, config=config, train_config=train_config)

    loaded_model, loaded_opt, step, loss, loaded_cfg, loaded_tcfg = load_checkpoint(ckpt_path, device)
    assert step == 5
    assert pytest.approx(loss, 1e-4) == 2.34
    assert loaded_cfg.d_model == config.d_model
    assert loaded_tcfg.batch_size == train_config.batch_size

def test_overfit_tiny_batch(tmp_path):
    device = torch.device("cpu")
    config = GPTConfig(vocab_size=30, max_seq_len=8, d_model=32, n_heads=2, n_layers=2, dropout=0.0)
    model = MiniGPT(config)
    repeating_pattern = [1, 2, 3, 4, 5, 6, 7, 8, 9] * 10
    dataset = TextDataset(repeating_pattern, seq_len=8)

    train_config = TrainConfig(
        batch_size=2,
        learning_rate=1e-2,
        min_learning_rate=1e-2,
        warmup_steps=0,
        max_steps=150,
        eval_interval=50,
        save_interval=150,
    )

    trainer = Trainer(
        model=model,
        train_dataset=dataset,
        val_dataset=dataset,
        train_config=train_config,
        run_dir=str(tmp_path),
        device=device,
    )
    history = trainer.train()

    initial_loss = history["train_loss"][0]
    final_loss = history["train_loss"][-1]
    assert final_loss < 0.3
    assert final_loss < initial_loss
