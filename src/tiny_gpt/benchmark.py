"""Benchmark tokens/sec and peak VRAM for fp32, fp16 AMP, and torch.compile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from tiny_gpt.config import load_config
from tiny_gpt.model import TinyGPT


def _bench_mode(
    name: str,
    model_cfg,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    use_compile: bool,
    warmup_steps: int = 5,
    measure_steps: int = 20,
) -> dict:
    model = TinyGPT(model_cfg).to(device)
    model.train()

    if use_compile:
        try:
            model = torch.compile(model)
        except Exception as exc:
            return {"mode": name, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    x = torch.randint(0, model_cfg.vocab_size, (batch_size, model_cfg.context_length), device=device)
    y = torch.randint(0, model_cfg.vocab_size, (batch_size, model_cfg.context_length), device=device)

    def _step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
            _, loss = model(x, targets=y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    try:
        for _ in range(warmup_steps):
            _step()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        for _ in range(measure_steps):
            _step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    except Exception as exc:
        return {"mode": name, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    tokens_total = measure_steps * batch_size * model_cfg.context_length
    tok_per_sec = tokens_total / max(elapsed, 1e-6)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )

    return {
        "mode": name,
        "status": "ok",
        "tokens_per_sec": round(tok_per_sec, 1),
        "ms_per_micro_step": round((elapsed / measure_steps) * 1000.0, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }


def run_benchmark(config_path: str = "configs/default.yaml", out_path: str = "artifacts/benchmark.json") -> list[dict]:
    cfg = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Benchmarking on {device} (batch_size={cfg.train.batch_size}, seq_len={cfg.model.context_length})...")

    modes = [
        ("fp32", False, False),
        ("fp16_amp", True, False),
        ("fp16_amp_compile", True, True),
    ]
    results: list[dict] = []
    for name, use_amp, use_compile in modes:
        res = _bench_mode(name, cfg.model, cfg.train.batch_size, device, use_amp, use_compile)
        results.append(res)
        print(f"  {res}")

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark TinyGPT throughput and VRAM.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--out", type=str, default="artifacts/benchmark.json")
    args = parser.parse_args()
    run_benchmark(args.config, args.out)
