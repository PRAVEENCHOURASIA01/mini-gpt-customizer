import pytest
from minigpt.autoconfig import autoconfigure_pipeline
from minigpt.data import DatasetStats

def test_autoconfig_tiers():
    stats_micro = DatasetStats(
        total_characters=50_000,
        total_words=10_000,
        total_lines=500,
        unique_characters=50,
        estimated_tokens=13_000,
    )
    decision_micro = autoconfigure_pipeline(stats_micro)
    assert decision_micro.dataset_tier == "micro"
    assert decision_micro.gpt_config.d_model == 128
    assert decision_micro.vocab_size == 512

    stats_small = DatasetStats(
        total_characters=800_000,
        total_words=150_000,
        total_lines=8_000,
        unique_characters=80,
        estimated_tokens=195_000,
    )
    decision_small = autoconfigure_pipeline(stats_small)
    assert decision_small.dataset_tier == "small"
    assert decision_small.gpt_config.d_model == 256
    assert decision_small.vocab_size == 1024

    stats_base = DatasetStats(
        total_characters=5_000_000,
        total_words=1_000_000,
        total_lines=40_000,
        unique_characters=100,
        estimated_tokens=1_300_000,
    )
    decision_base = autoconfigure_pipeline(stats_base)
    assert decision_base.dataset_tier == "base"
    assert decision_base.gpt_config.d_model == 384
    assert decision_base.vocab_size == 2048
