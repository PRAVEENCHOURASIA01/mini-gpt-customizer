import json
import os
import pytest
from minigpt.data import DatasetStats
from minigpt.evaluate import EvalResult
from minigpt.report import generate_model_card, generate_notebook, generate_report

def test_generate_notebook(tmp_path):
    stats = DatasetStats(1000, 200, 20, 40, 260)
    config = {
        "dataset_tier": "micro",
        "reasoning": "Test autoconfig reasoning",
        "model_config": {
            "max_seq_len": 64,
            "d_model": 64,
            "n_heads": 2,
            "n_layers": 2,
            "vocab_size": 256,
        },
        "train_config": {"max_steps": 10, "batch_size": 2},
    }
    eval_result = EvalResult(
        loss=2.5,
        perplexity=12.18,
        total_tokens=100,
        top_losses=[{"rank": 1.0, "loss": 5.4}],
    )
    generations = {"Hello": {"0.8": "Hello world"}}
    nb_path = str(tmp_path / "result.ipynb")

    generate_notebook("test_run", stats, config, eval_result, generations, nb_path)
    assert os.path.exists(nb_path)

    with open(nb_path, "r", encoding="utf-8") as f:
        nb_data = json.load(f)
    assert "cells" in nb_data
    assert len(nb_data["cells"]) > 0
    for cell in nb_data["cells"]:
        if cell["cell_type"] == "code":
            assert "#" not in "".join(cell["source"])

def test_generate_report_and_model_card(tmp_path):
    stats = DatasetStats(1000, 200, 20, 40, 260)
    config = {
        "dataset_tier": "micro",
        "reasoning": "Test reasoning",
        "model_config": {
            "max_seq_len": 64,
            "d_model": 64,
            "n_heads": 2,
            "n_layers": 2,
            "vocab_size": 256,
        },
    }
    eval_result = EvalResult(loss=2.5, perplexity=12.18, total_tokens=100, top_losses=[])

    report_path = str(tmp_path / "report.md")
    model_card_path = str(tmp_path / "model_card.md")

    generate_report("test_run", stats, config, eval_result, report_path)
    generate_model_card("test_run", stats, config, eval_result, model_card_path)

    assert os.path.exists(report_path)
    assert os.path.exists(model_card_path)

    with open(report_path, "r", encoding="utf-8") as f:
        report_text = f.read()
    assert "Executive Summary" in report_text
    assert "12.18" in report_text

    with open(model_card_path, "r", encoding="utf-8") as f:
        card_text = f.read()
    assert "Model Card" in card_text
    assert "Intended Use" in card_text
