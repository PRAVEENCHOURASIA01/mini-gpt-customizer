import json
import os
import re
from typing import Dict, List, Tuple

class BPETokenizer:
    def __init__(self) -> None:
        self.special_tokens: Dict[str, int] = {
            "<pad>": 0,
            "<unk>": 1,
            "<bos>": 2,
            "<eos>": 3,
        }
        self.inverse_special_tokens: Dict[int, str] = {
            idx: token for token, idx in self.special_tokens.items()
        }
        self.vocab: Dict[int, bytes] = {}
        self.inverse_vocab: Dict[bytes, int] = {}
        self.merges: Dict[Tuple[int, int], int] = {}
        self._initialize_base_vocab()

    def _initialize_base_vocab(self) -> None:
        self.vocab = {}
        self.inverse_vocab = {}
        for token, idx in self.special_tokens.items():
            token_bytes = token.encode("utf-8")
            self.vocab[idx] = token_bytes
            self.inverse_vocab[token_bytes] = idx
        offset = len(self.special_tokens)
        for b in range(256):
            token_bytes = bytes([b])
            token_id = offset + b
            self.vocab[token_id] = token_bytes
            self.inverse_vocab[token_bytes] = token_id

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_id(self) -> int:
        return self.special_tokens["<pad>"]

    @property
    def unk_id(self) -> int:
        return self.special_tokens["<unk>"]

    @property
    def bos_id(self) -> int:
        return self.special_tokens["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.special_tokens["<eos>"]

    def _get_stats(self, token_ids: List[int]) -> Dict[Tuple[int, int], int]:
        counts: Dict[Tuple[int, int], int] = {}
        for pair in zip(token_ids, token_ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def _merge(self, token_ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
        merged: List[int] = []
        i = 0
        pair_first, pair_second = pair
        while i < len(token_ids):
            if i < len(token_ids) - 1 and token_ids[i] == pair_first and token_ids[i + 1] == pair_second:
                merged.append(new_id)
                i += 2
            else:
                merged.append(token_ids[i])
                i += 1
        return merged

    def train(self, text: str, target_vocab_size: int, verbose: bool = False) -> None:
        self._initialize_base_vocab()
        self.merges = {}
        raw_bytes = list(text.encode("utf-8"))
        offset = len(self.special_tokens)
        token_ids: List[int] = [offset + b for b in raw_bytes]
        num_merges = target_vocab_size - len(self.vocab)
        for step in range(num_merges):
            stats = self._get_stats(token_ids)
            if not stats:
                break
            best_pair = max(stats, key=stats.get)
            if stats[best_pair] < 2:
                break
            new_id = len(self.vocab)
            token_ids = self._merge(token_ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            self.inverse_vocab[self.vocab[new_id]] = new_id

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return []
        raw_bytes = list(text.encode("utf-8"))
        offset = len(self.special_tokens)
        token_ids: List[int] = [offset + b for b in raw_bytes]
        while len(token_ids) >= 2:
            stats = self._get_stats(token_ids)
            pairs_in_merges = {pair: self.merges[pair] for pair in stats if pair in self.merges}
            if not pairs_in_merges:
                break
            best_pair = min(pairs_in_merges, key=lambda p: self.merges[p])
            token_ids = self._merge(token_ids, best_pair, self.merges[best_pair])
        if add_special_tokens:
            return [self.bos_id] + token_ids + [self.eos_id]
        return token_ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        part_bytes: List[bytes] = []
        for tid in token_ids:
            if tid in self.inverse_special_tokens:
                if not skip_special_tokens:
                    part_bytes.append(self.inverse_special_tokens[tid].encode("utf-8"))
                continue
            if tid in self.vocab:
                part_bytes.append(self.vocab[tid])
            else:
                part_bytes.append(b"?")
        full_bytes = b"".join(part_bytes)
        return full_bytes.decode("utf-8", errors="replace")

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        serialized_merges = [
            {"pair": list(pair), "new_id": new_id}
            for pair, new_id in self.merges.items()
        ]
        data = {
            "special_tokens": self.special_tokens,
            "merges": serialized_merges,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> "BPETokenizer":
        tokenizer = cls()
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        tokenizer.special_tokens = data["special_tokens"]
        tokenizer.inverse_special_tokens = {
            idx: token for token, idx in tokenizer.special_tokens.items()
        }
        tokenizer._initialize_base_vocab()
        for item in data["merges"]:
            pair = (int(item["pair"][0]), int(item["pair"][1]))
            new_id = int(item["new_id"])
            tokenizer.merges[pair] = new_id
            tokenizer.vocab[new_id] = tokenizer.vocab[pair[0]] + tokenizer.vocab[pair[1]]
            tokenizer.inverse_vocab[tokenizer.vocab[new_id]] = new_id
        return tokenizer
