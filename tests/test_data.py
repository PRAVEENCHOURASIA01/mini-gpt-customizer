import os
import pytest
from minigpt.data import clean_text, compute_statistics, load_text, split_text

def test_clean_text_normalizes_spaces_and_newlines():
    raw = "Hello   world!\r\nLine 2.\n\n\n\nLine 3.  "
    cleaned = clean_text(raw)
    assert cleaned == "Hello world!\nLine 2.\n\nLine 3."

def test_compute_statistics():
    sample = "The quick brown fox jumps over the lazy dog."
    stats = compute_statistics(sample)
    assert stats.total_characters == len(sample)
    assert stats.total_words == 9
    assert stats.total_lines == 1
    assert stats.unique_characters > 0
    assert stats.estimated_tokens >= 9

def test_split_text_ratios():
    dummy = "A" * 1000
    train, val, test = split_text(dummy, train_ratio=0.8, val_ratio=0.1)
    assert len(train) == 800
    assert len(val) == 100
    assert len(test) == 100
    assert train + val + test == dummy

def test_load_text_from_file(tmp_path):
    test_file = tmp_path / "sample.txt"
    test_file.write_text("Test content\nLine 2", encoding="utf-8")
    loaded = load_text(str(test_file))
    assert loaded == "Test content\nLine 2"

def test_load_text_from_directory(tmp_path):
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("Part 1", encoding="utf-8")
    f2.write_text("Part 2", encoding="utf-8")
    loaded = load_text(str(tmp_path))
    assert "Part 1" in loaded
    assert "Part 2" in loaded
