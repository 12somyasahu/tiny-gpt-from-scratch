# TinyGPT from Scratch

A small (~12.3M parameter) decoder-only GPT language model implemented and trained **from scratch in PyTorch**—no pretrained weights and no ready-made Transformer classes (`nn.Transformer` / `nn.MultiheadAttention`).

## Architecture

```mermaid
flowchart TD
    A["Input Token IDs (B, T)"] --> B["Token Embedding (wte: 4096 x 384)"]
    P["Positions 0..T-1"] --> C["Positional Embedding (wpe: 256 x 384)"]
    B --> D["Add + Dropout (0.1)"]
    C --> D
    D --> E["6x Transformer Blocks"]
    subgraph Block ["Transformer Block (x6)"]
        F["LayerNorm -> Causal Multi-Head Attention (6 heads, mask)"] --> G["Residual Add"]
        G --> H["LayerNorm -> MLP (384 -> 1536 GELU -> 384)"] --> I["Residual Add"]
    end
    E --> J["Final LayerNorm (ln_f)"]
    J --> K["Tied LM Head (384 -> 4096)"]
    K --> L["Next-Token Logits (B, T, 4096)"]
```

## Hardware Used

- **GPU**: NVIDIA GeForce RTX 3050 6GB Laptop GPU (6,144 MiB VRAM)
- **CUDA / PyTorch**: PyTorch `2.7.1+cu118` (CUDA `11.8`)
- **System**: 23.7 GB RAM, Windows 11, Python `3.12.10`

## Setup

```powershell
# 1. Create a virtual environment keeping system CUDA PyTorch
python -m venv .venv --system-site-packages
.\.venv\Scripts\activate

# 2. Install dependencies and package
pip install -r requirements.txt
pip install -e . --no-deps
```

## Usage

```powershell
# Prepare & deduplicate TinyStories splits (license: cdla-sharing-1.0)
python -m tiny_gpt.data

# Train custom BPE tokenizer (4,096 vocab) and cache uint16 .bin splits
python -m tiny_gpt.tokenizer

# Sanity check: overfit a single batch (dropout=0.0)
python -m tiny_gpt.train --overfit-test --overfit-steps 150

# Benchmark fp32 vs fp16 AMP vs torch.compile
python -m tiny_gpt.benchmark

# Train from scratch (4,500 steps)
python -m tiny_gpt.train

# Evaluate against bigram baseline + generate sample outputs
python -m tiny_gpt.evaluate --checkpoint checkpoints/best.pt

# Interactive demos
python app/cli.py --prompt "Once upon a time, a little robot"
python app/gradio_app.py

# Run CPU unit tests
pytest -v
```

## Real Results

### Dataset (`roneneldan/TinyStories`, `cdla-sharing-1.0`)
- **Train**: `226,132` unique stories (`51,523,415` tokens)
- **Validation**: `2,000` unique stories (`407,388` tokens)
- **Test**: `2,000` unique stories (`406,775` tokens)
- **Overlap across splits**: `0` duplicates

### Overfit Sanity Test (`dropout=0.0`, `150` steps on 1 batch)
- Loss dropped from **`8.3586`** ($\approx \ln 4096$) to **`0.0033`** in `8.88s`.

### Performance Benchmark (`batch_size=16`, `seq_len=256`, RTX 3050 6GB)

| Mode | Status | Throughput | Micro-step | Peak VRAM |
|---|---|---:|---:|---:|
| `fp32` | `ok` | `30,260.1 tok/s` | `135.36 ms` | `1,353.6 MB` |
| `fp16_amp` | `ok` | `54,863.1 tok/s` | `74.66 ms` | `994.9 MB` |
| `fp16_amp_compile` | `failed` | — | — | — |

> `torch.compile` failed on Windows with `TritonMissing: Cannot find a working triton installation`.

### Evaluation vs. Bigram Baseline (`4,500` steps, best checkpoint at step `4,250`)

| Model | Val Loss | Val Perplexity | Test Loss | Test Perplexity |
|---|---:|---:|---:|---:|
| Bigram Baseline (Laplace-smoothed) | `3.6836` | `39.79` | `3.6744` | `39.43` |
| **TinyGPT (12.3M params)** | **`1.9156`** | **`6.79`** | **`1.8853`** | **`6.59`** |

### Sample Outputs (Good & Bad)

- **Standard (`temp=0.8, top_k=40`)**:
  > *Once upon a time, a little girl named Lily found a toy car that she loved to play with. She showed it to her mommy and said, "Mommy, this car is so pretty!" Her mommy replied, "Yes, it is very pretty. It is an ordinary toy."*
- **Bad — High Temperature (`temp=1.8, top_k=None`)** (flat distribution samples rare subword fragments):
  > *Once upon a time, there was a big gippedouldAnna. Sp sniff very wellicescapvered like stars growingse bent ones down branches...*
- **Bad — Greedy Decoding (`temp=0.0, top_k=None`)** (gets stuck in repetitive loops):
  > *The cat sat on the mat and watched the cat. The cat was happy and said, "Thank you, cat. You are a good friend." The cat and the cat became good friends.*

## Limitations

- **Narrow domain**: Trained exclusively on a subset of TinyStories; it cannot answer general-knowledge questions, follow instructions, or write code.
- **Short context (`256` tokens)** and **small capacity (`12.3M` params)**: Stories can lose track of character consistency over longer passages.
- **Decoding sensitivity**: Greedy decoding (`temperature=0`) tends to repeat phrases, while high temperatures (`>1.2`) without `top_k` produce subword gibberish.
- **Windows `torch.compile`**: Not supported without a working Triton installation.
