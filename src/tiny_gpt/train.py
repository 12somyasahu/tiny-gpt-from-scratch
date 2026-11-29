"""Training loop with AMP, gradient accumulation/clipping, LR schedule, checkpoints, resume, and TensorBoard."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from tiny_gpt.config import Config, ModelConfig, load_config
from tiny_gpt.model import TinyGPT


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def get_batch(
    data: np.memmap | np.ndarray,
    batch_size: int,
    context_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (x, y) token sequences from a 1D token array."""
    max_start = len(data) - context_length - 1
    if max_start <= 0:
        raise ValueError(f"Token array length ({len(data)}) too small for context_length ({context_length}).")
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + context_length].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + context_length].astype(np.int64)) for i in ix])
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss(
    model: TinyGPT,
    data: np.memmap | np.ndarray,
    batch_size: int,
    context_length: int,
    eval_steps: int,
    device: torch.device,
    use_amp: bool,
) -> float:
    """Estimate average cross-entropy loss over `eval_steps` batches."""
    model.eval()
    losses: list[float] = []
    for _ in range(eval_steps):
        x, y = get_batch(data, batch_size, context_length, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
            _, loss = model(x, targets=y)
        losses.append(float(loss.item()))
    model.train()
    return float(sum(losses) / max(1, len(losses)))


def save_checkpoint(
    path: Path,
    model: TinyGPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    best_val_loss: float,
    cfg: Config,
) -> None:
    """Save model, optimizer, scaler, step, and config to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "step": step,
        "best_val_loss": best_val_loss,
        "config": asdict(cfg),
    }
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    model: TinyGPT,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    device: torch.device = torch.device("cpu"),
) -> tuple[int, float]:
    """Load checkpoint state into model (and optionally optimizer/scaler)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scaler is not None and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return int(ckpt.get("step", 0)), float(ckpt.get("best_val_loss", float("inf")))


def run_overfit_test(cfg: Config, steps: int = 150) -> None:
    """Sanity-check the model and training loop by overfitting a single tiny batch with dropout=0."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.train.seed)

    # Turn dropout off for the overfitting test
    overfit_model_cfg = ModelConfig(
        vocab_size=cfg.model.vocab_size,
        context_length=cfg.model.context_length,
        n_layer=cfg.model.n_layer,
        n_head=cfg.model.n_head,
        n_embd=cfg.model.n_embd,
        dropout=0.0,
    )
    model = TinyGPT(overfit_model_cfg).to(device)
    model.train()

    train_bin = Path(cfg.data.processed_dir) / "train.bin"
    train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")

    # Fixed single micro-batch of 4 sequences
    x, y = get_batch(train_data, batch_size=4, context_length=overfit_model_cfg.context_length, device=device)

    use_amp = cfg.train.use_amp and device.type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"Running overfit sanity test on {device} (dropout=0.0, amp={use_amp}, steps={steps})...")
    t0 = time.perf_counter()
    first_loss = None
    last_loss = None
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            _, loss = model(x, targets=y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        loss_val = float(loss.item())
        if first_loss is None:
            first_loss = loss_val
        last_loss = loss_val
        if step == 1 or step % 25 == 0 or step == steps:
            print(f"  overfit step {step:3d}/{steps} | loss = {loss_val:.4f}")

    elapsed = time.perf_counter() - t0
    print(f"Overfit test complete in {elapsed:.2f}s: initial loss = {first_loss:.4f} -> final loss = {last_loss:.4f}")


def train(cfg: Config, resume_path: str | None = None, max_steps_override: int | None = None) -> None:
    """Run full GPT training from config with optional checkpoint resume."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.train.seed)

    proc_dir = Path(cfg.data.processed_dir)
    train_data = np.memmap(proc_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(proc_dir / "val.bin", dtype=np.uint16, mode="r")

    model = TinyGPT(cfg.model).to(device)
    print(f"TinyGPT initialized on {device} with {model.count_parameters():,} parameters")

    # Separate weight-decayed (2D+) and non-decayed (1D norms/embeddings) parameters
    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.train.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.train.learning_rate,
        betas=(0.9, 0.95),
    )

    use_amp = cfg.train.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = Path(cfg.train.checkpoint_dir)
    start_step = 0
    best_val_loss = float("inf")

    if resume_path:
        rp = ckpt_dir / "latest.pt" if resume_path == "auto" else Path(resume_path)
        if rp.exists():
            start_step, best_val_loss = load_checkpoint(rp, model, optimizer, scaler, device=device)
            print(f"Resumed from {rp} at step {start_step} (best_val_loss={best_val_loss:.4f})")
        else:
            print(f"Resume checkpoint {rp} not found; starting from scratch.")

    max_steps = max_steps_override if max_steps_override is not None else cfg.train.max_steps
    writer = SummaryWriter(log_dir=cfg.train.log_dir)

    tokens_per_step = cfg.train.batch_size * cfg.model.context_length * cfg.train.grad_accum_steps
    model.train()

    for step in range(start_step, max_steps):
        t0 = time.perf_counter()
        lr = get_lr(step, cfg.train.warmup_steps, max_steps, cfg.train.learning_rate, cfg.train.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(cfg.train.grad_accum_steps):
            x, y = get_batch(train_data, cfg.train.batch_size, cfg.model.context_length, device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                _, loss = model(x, targets=y)
                scaled_loss = loss / cfg.train.grad_accum_steps
            scaler.scale(scaled_loss).backward()
            accum_loss += float(loss.item()) / cfg.train.grad_accum_steps

        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip))
        scaler.step(optimizer)
        scaler.update()

        dt = time.perf_counter() - t0
        tok_per_sec = tokens_per_step / max(dt, 1e-6)

        writer.add_scalar("train/loss", accum_loss, step + 1)
        writer.add_scalar("train/lr", lr, step + 1)
        writer.add_scalar("train/grad_norm", grad_norm, step + 1)
        writer.add_scalar("perf/tokens_per_sec", tok_per_sec, step + 1)

        if (step + 1) % 25 == 0 or step == start_step:
            print(
                f"step {step + 1:4d}/{max_steps} | loss {accum_loss:.4f} | "
                f"lr {lr:.2e} | {tok_per_sec:,.0f} tok/s | {dt:.2f}s/step"
            )

        if (step + 1) % cfg.train.eval_interval == 0 or (step + 1) == max_steps:
            val_loss = estimate_loss(
                model,
                val_data,
                cfg.train.batch_size,
                cfg.model.context_length,
                cfg.train.eval_steps,
                device,
                use_amp,
            )
            writer.add_scalar("val/loss", val_loss, step + 1)
            writer.add_scalar("val/perplexity", math.exp(min(val_loss, 20.0)), step + 1)
            print(f"  [eval] step {step + 1:4d} | val_loss = {val_loss:.4f} | ppl = {math.exp(min(val_loss, 20.0)):.2f}")

            save_checkpoint(ckpt_dir / "latest.pt", model, optimizer, scaler, step + 1, best_val_loss, cfg)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(ckpt_dir / "best.pt", model, optimizer, scaler, step + 1, best_val_loss, cfg)
                print(f"  [ckpt] saved new best.pt (val_loss={best_val_loss:.4f})")

        if (step + 1) % cfg.train.save_interval == 0:
            save_checkpoint(ckpt_dir / f"step_{step + 1}.pt", model, optimizer, scaler, step + 1, best_val_loss, cfg)

    writer.close()
    print(f"Training finished. Best val_loss = {best_val_loss:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TinyGPT from scratch.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint or 'auto' for latest.pt")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps from config")
    parser.add_argument("--overfit-test", action="store_true", help="Run tiny single-batch overfit test (dropout=0)")
    parser.add_argument("--overfit-steps", type=int, default=150)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.overfit_test:
        run_overfit_test(cfg, steps=args.overfit_steps)
    else:
        train(cfg, resume_path=args.resume, max_steps_override=args.max_steps)


if __name__ == "__main__":
    main()
