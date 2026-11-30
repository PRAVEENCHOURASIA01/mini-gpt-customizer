import os
import pytest
from minigpt.tokenizer import BPETokenizer

def test_tokenizer_base_initialization():
    tokenizer = BPETokenizer()
    assert tokenizer.vocab_size == 4 + 256
    assert tokenizer.pad_id == 0
    assert tokenizer.unk_id == 1
    assert tokenizer.bos_id == 2
    assert tokenizer.eos_id == 3

def test_tokenizer_training_and_merges():
    text = "abababacabababac"
    tokenizer = BPETokenizer()
    initial_vocab_size = tokenizer.vocab_size
    tokenizer.train(text, target_vocab_size=initial_vocab_size + 5)
    assert tokenizer.vocab_size == initial_vocab_size + 5
    assert len(tokenizer.merges) == 5

def test_tokenizer_round_trip():
    text = "Hello world! This is a mini GPT from scratch. Let's verify byte-pair encoding."
    tokenizer = BPETokenizer()
    tokenizer.train(text, target_vocab_size=tokenizer.vocab_size + 15)
    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)
    assert decoded == text

def test_tokenizer_special_tokens():
    text = "Testing special tokens"
    tokenizer = BPETokenizer()
    encoded = tokenizer.encode(text, add_special_tokens=True)
    assert encoded[0] == tokenizer.bos_id
    assert encoded[-1] == tokenizer.eos_id
    decoded_skip = tokenizer.decode(encoded, skip_special_tokens=True)
    assert decoded_skip == text
    decoded_no_skip = tokenizer.decode(encoded, skip_special_tokens=False)
    assert "<bos>" in decoded_no_skip
    assert "<eos>" in decoded_no_skip

def test_tokenizer_save_and_load(tmp_path):
    text = "Reproducibility and persistence test for custom tokenizer."
    tokenizer = BPETokenizer()
    tokenizer.train(text, target_vocab_size=tokenizer.vocab_size + 8)
    encoded_before = tokenizer.encode(text)

    save_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(save_path))

    loaded_tokenizer = BPETokenizer.load(str(save_path))
    assert loaded_tokenizer.vocab_size == tokenizer.vocab_size
    assert loaded_tokenizer.merges == tokenizer.merges
    encoded_after = loaded_tokenizer.encode(text)
    assert encoded_before == encoded_after
    assert loaded_tokenizer.decode(encoded_after) == text
