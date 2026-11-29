"""Command-line text generation demo for TinyGPT."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch

from tiny_gpt.config import load_config
from tiny_gpt.model import TinyGPT
from tiny_gpt.tokenizer import BPETokenizer
from tiny_gpt.train import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with TinyGPT.")
    parser.add_argument("--prompt", type=str, default="Once upon a time, a little girl named Lily")
    parser.add_argument("--max-new-tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = BPETokenizer.load(cfg.tokenizer.save_path)
    model = TinyGPT(cfg.model).to(device)
    load_checkpoint(Path(args.checkpoint), model, device=device)

    ids = tokenizer.encode(args.prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out_ids = model.generate(
        x,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        eos_id=tokenizer.eos_id,
    )[0].tolist()
    print(tokenizer.decode(out_ids, skip_special_tokens=True))


if __name__ == "__main__":
    main()
