"""Scoring shared by the baseline and the current app.

An answerable question is correct when the answer contains every expected fact and is not a
refusal. An unanswerable question is correct when the system says the answer isn't in the data.
"""

import json
import re
from pathlib import Path

REFUSAL = re.compile(
    r"(couldn't|could not|can't|cannot|didn't|did not) find (that|this|it|the answer|an answer)"
    r"|(isn't|is not|not) (in|mentioned in|covered in) (the|your|this) (data|document|text)"
    r"|(do not|don't) know",
    re.IGNORECASE,
)


def load_questions(path):
    for dataset in json.loads(Path(path).read_text(encoding="utf-8"))["datasets"]:
        yield dataset["file"], dataset["questions"]


def is_refusal(answer):
    return bool(REFUSAL.search(answer))


def is_correct(question, answer):
    if question["type"] == "unanswerable":
        return is_refusal(answer)
    if is_refusal(answer):
        return False
    return all(
        any(re.search(pattern, answer, re.IGNORECASE) for pattern in group)
        for group in question["facts"]
    )


def summarise(rows):
    def score(selected):
        right = sum(r["correct"] for r in selected)
        return {
            "correct": right,
            "total": len(selected),
            "percent": round(100 * right / len(selected), 1) if selected else None,
        }

    by_type = {t: score([r for r in rows if r["type"] == t]) for t in dict.fromkeys(r["type"] for r in rows)}
    return {
        "answerable": score([r for r in rows if r["type"] != "unanswerable"]),
        "unanswerable": score([r for r in rows if r["type"] == "unanswerable"]),
        "by_type": by_type,
    }
