"""Configuration dataclasses and YAML loader."""

from dataclasses import dataclass, field
from pathlib import Path
import yaml


@dataclass
class DataConfig:
    dataset_name: str = "roneneldan/TinyStories"
    hf_cache_dir: str = ".hf_cache"
    processed_dir: str = "data/processed"
    max_train_stories: int = 250000
    max_val_stories: int = 2000
    max_test_stories: int = 2000
    train_bytes: int = 209715200
    val_bytes: int = 4194304
    min_chars: int = 50
    max_chars: int = 4000
    seed: int = 42


@dataclass
class TokenizerConfig:
    vocab_size: int = 4096
    save_path: str = "artifacts/tokenizer.json"
    train_max_stories: int = 25000


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    context_length: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1


@dataclass
class TrainConfig:
    batch_size: int = 16
    grad_accum_steps: int = 4
    max_steps: int = 4500
    learning_rate: float = 6.0e-4
    min_lr: float = 6.0e-5
    warmup_steps: int = 150
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    use_amp: bool = True
    eval_interval: int = 250
    eval_steps: int = 50
    save_interval: int = 500
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "runs"
    seed: int = 42


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def load_config(path: str | Path = "configs/default.yaml") -> Config:
    """Load configuration from a YAML file into typed dataclasses."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return Config(
        data=DataConfig(**raw.get("data", {})),
        tokenizer=TokenizerConfig(**raw.get("tokenizer", {})),
        model=ModelConfig(**raw.get("model", {})),
        train=TrainConfig(**raw.get("train", {})),
    )
