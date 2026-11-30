import argparse
import datetime
import json
import os
import sys
import yaml
import torch
from minigpt.autoconfig import autoconfigure_pipeline
from minigpt.data import clean_text, compute_statistics, load_text, split_text
from minigpt.evaluate import evaluate_model
from minigpt.generate import generate
from minigpt.model import MiniGPT
from minigpt.tokenizer import BPETokenizer
from minigpt.export import benchmark_export, export_to_onnx, update_manifest
from minigpt.report import generate_model_card, generate_notebook, generate_report
from minigpt.train import TextDataset, Trainer, load_checkpoint

def select_device() -> torch.device:
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")

def run_pipeline(data_path: str, run_name: str) -> str:
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    full_run_name = f"{timestamp}_{run_name}"
    run_dir = os.path.join("runs", full_run_name)
    os.makedirs(run_dir, exist_ok=True)

    raw_text = load_text(data_path)
    cleaned = clean_text(raw_text)
    stats = compute_statistics(cleaned)
    decision = autoconfigure_pipeline(stats)

    config_dump = {
        "dataset_tier": decision.dataset_tier,
        "reasoning": decision.reasoning,
        "model_config": decision.gpt_config.__dict__,
        "train_config": decision.train_config.__dict__,
    }
    with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(config_dump, f, sort_keys=False)

    train_text, val_text, test_text = split_text(cleaned)

    tokenizer = BPETokenizer()
    tokenizer.train(train_text, target_vocab_size=decision.vocab_size)
    tokenizer_path = os.path.join(run_dir, "tokenizer.json")
    tokenizer.save(tokenizer_path)

    train_tokens = tokenizer.encode(train_text)
    val_tokens = tokenizer.encode(val_text)
    test_tokens = tokenizer.encode(test_text)

    seq_len = decision.gpt_config.max_seq_len
    train_dataset = TextDataset(train_tokens, seq_len=seq_len)
    val_dataset = TextDataset(val_tokens, seq_len=seq_len)
    test_dataset = TextDataset(test_tokens, seq_len=seq_len)

    actual_vocab_size = tokenizer.vocab_size
    decision.gpt_config.vocab_size = actual_vocab_size
    model = MiniGPT(decision.gpt_config)

    device = select_device()
    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        train_config=decision.train_config,
        run_dir=run_dir,
        device=device,
    )
    history = trainer.train()

    eval_result = evaluate_model(model, test_dataset, batch_size=decision.train_config.batch_size, device=device)

    sample_prompts = ["The", "To be", "In the beginning"]
    generations = {}
    for p in sample_prompts:
        generations[p] = {
            "0.2": generate(model, tokenizer, prompt=p, max_new_tokens=30, temperature=0.2, device=device),
            "0.8": generate(model, tokenizer, prompt=p, max_new_tokens=30, temperature=0.8, device=device),
        }

    nb_path = os.path.join("notebooks", f"{full_run_name}.ipynb")
    generate_notebook(full_run_name, stats, config_dump, eval_result, generations, nb_path)

    report_path = os.path.join("docs", full_run_name, "report.md")
    generate_report(full_run_name, stats, config_dump, eval_result, report_path)

    model_card_path = os.path.join("docs", full_run_name, "model_card.md")
    generate_model_card(full_run_name, stats, config_dump, eval_result, model_card_path)

    export_dir = os.path.join(run_dir, "export")
    fp32_onnx, int8_onnx = export_to_onnx(model, export_dir, seq_len=min(64, seq_len))
    export_bench = benchmark_export(model, fp32_onnx, int8_onnx, seq_len=min(64, seq_len))

    manifest_path = os.path.join("runs", "manifest.json")
    date_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    update_manifest(
        manifest_path=manifest_path,
        run_name=full_run_name,
        date_str=date_str,
        dataset=data_path,
        perplexity=eval_result.perplexity,
        export_path=int8_onnx,
    )

    with open(report_path, "r", encoding="utf-8") as f:
        report_md = f.read()
    with open(model_card_path, "r", encoding="utf-8") as f:
        model_card_md = f.read()
    with open(nb_path, "r", encoding="utf-8") as f:
        notebook_json = json.load(f)

    run_summary = {
        "name": full_run_name,
        "date": date_str,
        "dataset": data_path,
        "engine": f"pytorch-{device.type}",
        "stats": stats.__dict__,
        "config": config_dump,
        "param_count": model.count_parameters(),
        "history": history,
        "eval_result": {
            "loss": round(eval_result.loss, 4),
            "perplexity": round(eval_result.perplexity, 2),
            "total_tokens": eval_result.total_tokens,
            "top_losses": eval_result.top_losses,
        },
        "generations": generations,
        "report_md": report_md,
        "model_card_md": model_card_md,
        "notebook_json": notebook_json,
        "export_bench": {
            **export_bench.__dict__,
            "export_path": int8_onnx,
        },
    }
    with open(os.path.join(run_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    return full_run_name

def main() -> None:
    parser = argparse.ArgumentParser(description="mini-gpt-customizer CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Execute complete automated pipeline")
    run_parser.add_argument("--data", type=str, required=True, help="Path to plaintext dataset")
    run_parser.add_argument("--name", type=str, required=True, help="Run name identifier")

    gen_parser = subparsers.add_parser("generate", help="Generate text from a run checkpoint")
    gen_parser.add_argument("--run", type=str, required=True, help="Run directory or identifier")
    gen_parser.add_argument("--prompt", type=str, required=True, help="Input prompt text")
    gen_parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")

    serve_parser = subparsers.add_parser("serve", help="Start local web UI and PyTorch API server")
    serve_parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    serve_parser.add_argument("--port", type=int, default=8000, help="Bind port")

    args = parser.parse_args()

    if args.command == "run":
        run_pipeline(args.data, args.name)
    elif args.command == "generate":
        target_dir = args.run if os.path.exists(args.run) else os.path.join("runs", args.run)
        tok_path = os.path.join(target_dir, "tokenizer.json")
        tokenizer = BPETokenizer.load(tok_path)
        ckpts = sorted(os.listdir(os.path.join(target_dir, "checkpoints")))
        latest_ckpt = os.path.join(target_dir, "checkpoints", ckpts[-1])
        device = select_device()
        model, _, _, _, _, _ = load_checkpoint(latest_ckpt, device)
        out = generate(model, tokenizer, prompt=args.prompt, temperature=args.temperature, device=device)
        print(out)
    elif args.command == "serve":
        from minigpt.server import start_server
        start_server(host=args.host, port=args.port)

if __name__ == "__main__":
    main()
