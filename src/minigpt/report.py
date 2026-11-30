import json
import os
from typing import Dict, List, Optional
try:
    import nbformat as nbf
except ImportError:
    nbf = None
from minigpt.data import DatasetStats
from minigpt.evaluate import EvalResult

def generate_notebook(
    run_name: str,
    stats: DatasetStats,
    config: dict,
    eval_result: EvalResult,
    sample_generations: Dict[str, Dict[str, str]],
    output_path: str,
) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    title_md = f"# Experiment Results: {run_name}\n\nAutomated post-training analysis and evaluation report."
    stats_md = (
        "## Dataset Profile\n\n"
        f"- Total Characters: {stats.total_characters:,}\n"
        f"- Total Words: {stats.total_words:,}\n"
        f"- Total Lines: {stats.total_lines:,}\n"
        f"- Unique Characters: {stats.unique_characters:,}\n"
        f"- Estimated Tokens: {stats.estimated_tokens:,}"
    )
    cfg_md = (
        "## Model & Training Configuration\n\n"
        f"- Dataset Tier: {config.get('dataset_tier')}\n"
        f"- Context Length: {config['model_config']['max_seq_len']}\n"
        f"- Embedding Dimension: {config['model_config']['d_model']}\n"
        f"- Attention Heads: {config['model_config']['n_heads']}\n"
        f"- Transformer Layers: {config['model_config']['n_layers']}\n"
        f"- Vocabulary Size: {config['model_config']['vocab_size']}\n"
        f"- Training Steps: {config['train_config']['max_steps']}\n"
        f"- Batch Size: {config['train_config']['batch_size']}\n\n"
        f"**Reasoning**: {config.get('reasoning')}"
    )
    eval_md = (
        "## Evaluation Metrics\n\n"
        f"- Test Loss: {eval_result.loss:.4f}\n"
        f"- Test Perplexity: {eval_result.perplexity:.2f}\n"
        f"- Evaluated Test Tokens: {eval_result.total_tokens:,}"
    )
    loss_curve_code = (
        "import os\n"
        "from IPython.display import Image, display\n"
        f"plot_path = os.path.join('runs', '{run_name}', 'logs', 'training_curves.png')\n"
        "if os.path.exists(plot_path):\n"
        "    display(Image(filename=plot_path))"
    )
    gen_md_parts = ["## Sample Text Generations\n"]
    for prompt, temps in sample_generations.items():
        gen_md_parts.append(f"### Prompt: `{prompt}`\n")
        for temp_label, text in temps.items():
            gen_md_parts.append(f"**Temperature {temp_label}**:\n> {text}\n")
    gen_md = "\n".join(gen_md_parts)

    error_md_parts = [
        "## Error Analysis: Highest Token Losses\n\n"
        "Tokens with highest individual cross-entropy surprise on test split:\n\n"
        "| Rank | Loss |\n|---|---|\n"
    ]
    for item in eval_result.top_losses:
        error_md_parts.append(f"| {int(item['rank'])} | {item['loss']:.4f} |\n")
    error_md = "".join(error_md_parts)

    if nbf is not None:
        nb = nbf.v4.new_notebook()
        cells = [
            nbf.v4.new_markdown_cell(title_md),
            nbf.v4.new_markdown_cell(stats_md),
            nbf.v4.new_markdown_cell(cfg_md),
            nbf.v4.new_markdown_cell(eval_md),
            nbf.v4.new_code_cell(loss_curve_code),
            nbf.v4.new_markdown_cell(gen_md),
            nbf.v4.new_markdown_cell(error_md),
        ]
        nb.cells = cells
        with open(output_path, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
    else:
        nb_json = {
            "cells": [
                {"cell_type": "markdown", "metadata": {}, "source": [title_md]},
                {"cell_type": "markdown", "metadata": {}, "source": [stats_md]},
                {"cell_type": "markdown", "metadata": {}, "source": [cfg_md]},
                {"cell_type": "markdown", "metadata": {}, "source": [eval_md]},
                {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [loss_curve_code]},
                {"cell_type": "markdown", "metadata": {}, "source": [gen_md]},
                {"cell_type": "markdown", "metadata": {}, "source": [error_md]},
            ],
            "metadata": {
                "language_info": {"name": "python"}
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(nb_json, f, indent=2)

    return output_path

def generate_report(
    run_name: str,
    stats: DatasetStats,
    config: dict,
    eval_result: EvalResult,
    output_path: str,
) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    content = (
        f"# Training Report: {run_name}\n\n"
        "## Executive Summary\n"
        f"Automated training run `{run_name}` completed with a final test perplexity of **{eval_result.perplexity:.2f}** "
        f"and cross-entropy loss of **{eval_result.loss:.4f}** across {eval_result.total_tokens:,} test tokens.\n\n"
        "## Dataset Profile\n"
        f"- Total Characters: {stats.total_characters:,}\n"
        f"- Total Words: {stats.total_words:,}\n"
        f"- Estimated Tokens: {stats.estimated_tokens:,}\n\n"
        "## Model Configuration & Rationale\n"
        f"- Architecture: Decoder-only Transformer ({config['model_config']['n_layers']} layers, {config['model_config']['d_model']} d_model, {config['model_config']['n_heads']} heads)\n"
        f"- Vocabulary Size: {config['model_config']['vocab_size']}\n"
        f"- Context Length: {config['model_config']['max_seq_len']}\n"
        f"- Selection Rationale: {config.get('reasoning')}\n\n"
        "## Results & Limitations\n"
        f"- Test Loss: {eval_result.loss:.4f}\n"
        f"- Test Perplexity: {eval_result.perplexity:.2f}\n"
        "- Limitations: Trained on a small domain-specific dataset with a sub-50M parameter scale. Hallucinations and syntactic degradation may occur on long generation horizons.\n"
    )
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    return output_path

def generate_model_card(
    run_name: str,
    stats: DatasetStats,
    config: dict,
    eval_result: EvalResult,
    output_path: str,
) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    content = (
        f"# Model Card: {run_name}\n\n"
        "## Model Details\n"
        "- Model Type: Autoregressive Decoder-Only Transformer (GPT Architecture)\n"
        "- Framework: PyTorch (from scratch, no third-party transformer libraries)\n"
        f"- Parameters: ~{config['model_config']['n_layers'] * config['model_config']['d_model'] * config['model_config']['d_model'] * 12 // 1_000_000 + 2}M\n"
        "- License: MIT\n\n"
        "## Intended Use\n"
        "- Primary Use: Educational research, lightweight text generation, and local edge deployment on Apple Silicon.\n"
        "- Out-of-Scope Use: High-stakes decision making, production conversational chat, or medical/legal guidance.\n\n"
        "## Training Data\n"
        f"- Dataset Character Volume: {stats.total_characters:,} characters\n"
        f"- Estimated Word Volume: {stats.total_words:,} words\n"
        "- Train/Val/Test Split: 90% / 5% / 5%\n\n"
        "## Evaluation Metrics\n"
        f"- Test Cross-Entropy Loss: {eval_result.loss:.4f}\n"
        f"- Test Perplexity: {eval_result.perplexity:.2f}\n\n"
        "## Risks and Ethical Considerations\n"
        "The model reflects only the statistical patterns of its input training text without factual verification or alignment filtering."
    )
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    return output_path
