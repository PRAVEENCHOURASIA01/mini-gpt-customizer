import json
import os
import pytest
import torch
from minigpt.export import benchmark_export, export_to_onnx, update_manifest
from minigpt.model import GPTConfig, MiniGPT

def test_export_to_onnx_and_manifest(tmp_path):
    config = GPTConfig(vocab_size=50, max_seq_len=16, d_model=32, n_heads=2, n_layers=2)
    model = MiniGPT(config)
    export_dir = str(tmp_path / "export")

    fp32_path, int8_path = export_to_onnx(model, export_dir, seq_len=8)
    assert os.path.exists(fp32_path)
    assert os.path.exists(int8_path)
    assert os.path.getsize(fp32_path) > 0

    bench = benchmark_export(model, fp32_path, int8_path, seq_len=8, iterations=3)
    assert bench.fp32_size_mb > 0.0
    assert bench.fp32_latency_ms > 0.0

    manifest_path = str(tmp_path / "manifest.json")
    update_manifest(
        manifest_path=manifest_path,
        run_name="test_run",
        date_str="2026-11-30 12:00:00",
        dataset="dummy.txt",
        perplexity=15.4,
        export_path=int8_path,
    )
    assert os.path.exists(manifest_path)

    with open(manifest_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    assert len(records) == 1
    assert records[0]["name"] == "test_run"
    assert records[0]["perplexity"] == 15.4
