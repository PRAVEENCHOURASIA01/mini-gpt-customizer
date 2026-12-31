"""Run the test questions through the old project (Git tag v1-from-scratch).

    git worktree add ../v1 v1-from-scratch
    python eval/baseline.py ../v1 ngram          # the engine behind the old hosted site
    python eval/baseline.py ../v1 pytorch        # the old local from-scratch GPT

Each engine is trained on one sample dataset with its own automatic settings, then given each
question as the prompt. Only the text it adds after the question is kept. Score the results with
`node eval/scoring.js <file>`.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MAX_NEW_TOKENS = 120
SEED = 0


def ngram_engine(v1, text):
    sys.path.insert(0, str(v1 / "api"))
    import index as old

    old.RUNS_ROOT = str(v1 / "runs-baseline")
    random.seed(SEED)
    state = old.train_serverless_run("baseline", text)["model_state"]
    tokenizer = old.ServerlessBPE.from_dict(state["tokenizer"])
    lm = old.ServerlessSubwordLM.from_dict(state["lm"])

    def ask(question):
        ids = tokenizer.encode(question)
        return tokenizer.decode(lm.generate_tokens(ids, max_new_tokens=MAX_NEW_TOKENS)[len(ids):])

    return ask


def pytorch_engine(v1, text):
    sys.path.insert(0, str(v1 / "src"))
    import tempfile

    import torch
    from minigpt.autoconfig import autoconfigure_pipeline
    from minigpt.data import clean_text, compute_statistics, split_text
    from minigpt.generate import generate
    from minigpt.model import MiniGPT
    from minigpt.tokenizer import BPETokenizer
    from minigpt.train import TextDataset, Trainer

    torch.manual_seed(SEED)
    cleaned = clean_text(text)
    decision = autoconfigure_pipeline(compute_statistics(cleaned))
    train_text, val_text, _ = split_text(cleaned)
    tokenizer = BPETokenizer()
    tokenizer.train(train_text, target_vocab_size=decision.vocab_size)
    config = decision.gpt_config
    train_ids, val_ids = tokenizer.encode(train_text), tokenizer.encode(val_text)
    if len(val_ids) <= config.max_seq_len + 1:  # the old server falls back in the same way
        val_ids = train_ids
    # As shipped, v1 crashes here with an empty error when a file is smaller than one batch (the
    # shop CSV is). Shrink the batch so the old model still gets a fair try.
    train_config = decision.train_config
    train_config.batch_size = min(train_config.batch_size, (len(train_ids) - 1) // config.max_seq_len)
    config.vocab_size = tokenizer.vocab_size
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = MiniGPT(config).to(device)
    Trainer(
        model=model,
        train_dataset=TextDataset(train_ids, seq_len=config.max_seq_len),
        val_dataset=TextDataset(val_ids, seq_len=config.max_seq_len),
        train_config=train_config,
        run_dir=tempfile.mkdtemp(),
        device=device,
    ).train()

    def ask(question):
        # Keep prompt + answer inside the model's 128-token context.
        room = config.max_seq_len - len(tokenizer.encode(question))
        out = generate(model, tokenizer, question, max_new_tokens=min(MAX_NEW_TOKENS, room), device=device)
        return out[len(question):]

    return ask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("v1", type=Path)
    parser.add_argument("engine", choices=["ngram", "pytorch"])
    parser.add_argument("--dataset", help="only this file, for running datasets in parallel")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    build = ngram_engine if args.engine == "ngram" else pytorch_engine
    rows = []
    for dataset in json.loads((ROOT / "eval/questions.json").read_text(encoding="utf-8"))["datasets"]:
        file, questions = dataset["file"], dataset["questions"]
        if args.dataset and args.dataset not in file:
            continue
        started = time.time()
        ask = build(args.v1.resolve(), (ROOT / file).read_text(encoding="utf-8"))
        print(f"{file}: trained in {time.time() - started:.1f}s", flush=True)
        for q in questions:
            answer = ask(q["question"])
            rows.append({"id": q["id"], "type": q["type"], "question": q["question"],
                         "expected": q["expected"], "answer": answer})
    results = {"system": f"v1-from-scratch, {args.engine} engine", "rows": rows}
    args.out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
