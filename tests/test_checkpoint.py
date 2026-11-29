"""Unit tests for checkpoint saving and loading on CPU."""

import torch

from tiny_gpt.config import Config, ModelConfig
from tiny_gpt.model import TinyGPT
from tiny_gpt.train import load_checkpoint, save_checkpoint


def test_checkpoint_save_and_load_roundtrip(tmp_path) -> None:
    cfg = Config(
        model=ModelConfig(
            vocab_size=256,
            context_length=16,
            n_layer=2,
            n_head=2,
            n_embd=32,
            dropout=0.0,
        )
    )
    model = TinyGPT(cfg.model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    # Run one dummy step so optimizer state is populated
    x = torch.randint(0, 256, (2, 8))
    y = torch.randint(0, 256, (2, 8))
    _, loss = model(x, targets=y)
    loss.backward()
    optimizer.step()

    ckpt_path = tmp_path / "test_ckpt.pt"
    save_checkpoint(ckpt_path, model, optimizer, scaler, step=42, best_val_loss=1.234, cfg=cfg)

    model2 = TinyGPT(cfg.model)
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    scaler2 = torch.amp.GradScaler("cuda", enabled=False)
    step, best_val = load_checkpoint(ckpt_path, model2, optimizer2, scaler2, device=torch.device("cpu"))

    assert step == 42
    assert abs(best_val - 1.234) < 1e-6
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)
