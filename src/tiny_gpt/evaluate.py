"""Evaluation: val/test loss, perplexity, bigram baseline comparison, and sample outputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from tiny_gpt.config import load_config
from tiny_gpt.model import TinyGPT
from tiny_gpt.tokenizer import BPETokenizer
from tiny_gpt.train import estimate_loss, load_checkpoint, set_seed


def evaluate_bigram_baseline(
    train_data: np.memmap | np.ndarray,
    val_data: np.memmap | np.ndarray,
    test_data: np.memmap | np.ndarray,
    vocab_size: int,
    smoothing: float = 0.1,
) -> dict[str, float]:
    """Compute a Laplace-smoothed bigram language model baseline on the same token splits."""
    counts = np.full((vocab_size, vocab_size), smoothing, dtype=np.float64)
    # Vectorized bincount for (prev_tok, next_tok) pairs
    prev_tr = train_data[:-1].astype(np.int64)
    next_tr = train_data[1:].astype(np.int64)
    pair_ids = prev_tr * vocab_size + next_tr
    flat_counts = np.bincount(pair_ids, minlength=vocab_size * vocab_size)
    counts += flat_counts.reshape(vocab_size, vocab_size)

    row_sums = counts.sum(axis=1, keepdims=True)
    log_probs = np.log(counts / row_sums)

    def _nll(arr: np.memmap | np.ndarray) -> float:
        p = arr[:-1].astype(np.int64)
        n = arr[1:].astype(np.int64)
        return float(-log_probs[p, n].mean())

    val_loss = _nll(val_data)
    test_loss = _nll(test_data)
    return {
        "val_loss": round(val_loss, 4),
        "val_perplexity": round(math.exp(min(val_loss, 20.0)), 2),
        "test_loss": round(test_loss, 4),
        "test_perplexity": round(math.exp(min(test_loss, 20.0)), 2),
    }


def generate_samples(
    model: TinyGPT,
    tokenizer: BPETokenizer,
    device: torch.device,
) -> list[dict]:
    """Generate both standard and intentionally noisy/bad samples for honest evaluation."""
    prompts = [
        ("standard_story", "Once upon a time, a little girl named Lily", 0.8, 40, 120),
        ("standard_dialogue", "One day, a small dog found a shiny", 0.7, 30, 120),
        ("bad_high_temp", "Once upon a time, there was a", 1.8, None, 100),
        ("bad_greedy_loop", "The cat sat on the mat and", 0.0, None, 100),
    ]
    outputs: list[dict] = []
    for label, prompt, temp, top_k, max_toks in prompts:
        ids = tokenizer.encode(prompt)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out_ids = model.generate(
            x,
            max_new_tokens=max_toks,
            temperature=temp,
            top_k=top_k,
            eos_id=tokenizer.eos_id,
        )[0].tolist()
        text = tokenizer.decode(out_ids, skip_special_tokens=True)
        outputs.append(
            {
                "label": label,
                "prompt": prompt,
                "temperature": temp,
                "top_k": top_k,
                "text": text,
            }
        )
    return outputs


def run_evaluation(
    config_path: str = "configs/default.yaml",
    checkpoint_path: str = "checkpoints/best.pt",
    eval_steps: int = 100,
    out_path: str = "artifacts/eval_results.json",
) -> dict:
    cfg = load_config(config_path)
    set_seed(cfg.train.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    proc_dir = Path(cfg.data.processed_dir)
    train_data = np.memmap(proc_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(proc_dir / "val.bin", dtype=np.uint16, mode="r")
    test_data = np.memmap(proc_dir / "test.bin", dtype=np.uint16, mode="r")

    print("Computing bigram baseline...")
    bigram = evaluate_bigram_baseline(train_data, val_data, test_data, cfg.model.vocab_size)
    print(f"Bigram baseline: {bigram}")

    model = TinyGPT(cfg.model).to(device)
    step, ckpt_best_val = load_checkpoint(Path(checkpoint_path), model, device=device)
    use_amp = cfg.train.use_amp and device.type == "cuda"

    val_loss = estimate_loss(model, val_data, cfg.train.batch_size, cfg.model.context_length, eval_steps, device, use_amp)
    test_loss = estimate_loss(model, test_data, cfg.train.batch_size, cfg.model.context_length, eval_steps, device, use_amp)

    gpt_metrics = {
        "checkpoint": checkpoint_path,
        "step": step,
        "ckpt_best_val_loss": round(ckpt_best_val, 4),
        "val_loss": round(val_loss, 4),
        "val_perplexity": round(math.exp(min(val_loss, 20.0)), 2),
        "test_loss": round(test_loss, 4),
        "test_perplexity": round(math.exp(min(test_loss, 20.0)), 2),
    }
    print(f"TinyGPT metrics: {gpt_metrics}")

    tokenizer = BPETokenizer.load(cfg.tokenizer.save_path)
    samples = generate_samples(model, tokenizer, device)
    for s in samples:
        print(f"\n--- [{s['label']}] (temp={s['temperature']}, top_k={s['top_k']}) ---")
        print(s["text"])

    report = {"bigram": bigram, "tiny_gpt": gpt_metrics, "samples": samples}
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate TinyGPT vs bigram baseline.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--out", type=str, default="artifacts/eval_results.json")
    args = parser.parse_args()
    run_evaluation(args.config, args.checkpoint, args.eval_steps, args.out)
