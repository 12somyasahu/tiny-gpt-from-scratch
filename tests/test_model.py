"""Unit tests for TinyGPT tensor shapes, causal masking, and generation."""

import torch

from tiny_gpt.config import ModelConfig
from tiny_gpt.model import TinyGPT


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=512,
        context_length=32,
        n_layer=2,
        n_head=4,
        n_embd=64,
        dropout=0.0,
    )


def test_forward_shapes_and_loss() -> None:
    cfg = _tiny_cfg()
    model = TinyGPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (3, 16))
    targets = torch.randint(0, cfg.vocab_size, (3, 16))

    logits, loss = model(idx, targets=targets)
    assert logits.shape == (3, 16, cfg.vocab_size)
    assert loss is not None
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_causal_masking_prevents_future_leakage() -> None:
    """Changing future tokens must not alter logits at earlier positions."""
    cfg = _tiny_cfg()
    model = TinyGPT(cfg)
    model.eval()

    x1 = torch.randint(0, cfg.vocab_size, (1, 12))
    x2 = x1.clone()
    # Mutate tokens at positions 6..11
    x2[:, 6:] = (x2[:, 6:] + 17) % cfg.vocab_size

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    # Positions 0..5 must be identical
    assert torch.allclose(logits1[:, :6, :], logits2[:, :6, :], atol=1e-6)
    # Later positions should differ
    assert not torch.allclose(logits1[:, 6:, :], logits2[:, 6:, :], atol=1e-6)


def test_generate_respects_length_and_context() -> None:
    cfg = _tiny_cfg()
    model = TinyGPT(cfg)
    prompt = torch.randint(0, cfg.vocab_size, (2, 5))
    out = model.generate(prompt, max_new_tokens=10, temperature=0.8, top_k=20)
    assert out.shape == (2, 15)
