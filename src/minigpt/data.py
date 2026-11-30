import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Tuple

@dataclass
class DatasetStats:
    total_characters: int
    total_words: int
    total_lines: int
    unique_characters: int
    estimated_tokens: int

def load_text(path: str) -> str:
    if os.path.isdir(path):
        text_parts: List[str] = []
        for root, _, files in os.walk(path):
            for filename in sorted(files):
                if filename.endswith(".txt"):
                    file_path = os.path.join(root, filename)
                    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                        text_parts.append(f.read())
        return "\n".join(text_parts)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()

def clean_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[^\S\n]+", " ", normalized)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()

def compute_statistics(text: str) -> DatasetStats:
    total_characters = len(text)
    words = text.split()
    total_words = len(words)
    total_lines = len(text.splitlines())
    unique_characters = len(set(text))
    estimated_tokens = int(total_words * 1.3)
    return DatasetStats(
        total_characters=total_characters,
        total_words=total_words,
        total_lines=total_lines,
        unique_characters=unique_characters,
        estimated_tokens=estimated_tokens,
    )

def split_text(text: str, train_ratio: float = 0.9, val_ratio: float = 0.05) -> Tuple[str, str, str]:
    total_length = len(text)
    train_end = int(total_length * train_ratio)
    val_end = int(total_length * (train_ratio + val_ratio))
    train_text = text[:train_end]
    val_text = text[train_end:val_end]
    test_text = text[val_end:]
    return train_text, val_text, test_text
