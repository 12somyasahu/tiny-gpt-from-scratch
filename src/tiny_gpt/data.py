"""Dataset download, license check, cleaning, splitting, and token caching."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
from typing import Iterable

import numpy as np
from tqdm import tqdm

from tiny_gpt.config import Config


CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_story(text: str, min_chars: int = 50, max_chars: int = 4000) -> str | None:
    """Normalize whitespace, strip control characters, and filter by length."""
    if not isinstance(text, str):
        return None
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_CHAR_RE.sub("", text)
    text = MULTI_NEWLINE_RE.sub("\n\n", text).strip()
    if len(text) < min_chars or len(text) > max_chars:
        return None
    return text


def check_dataset_license(dataset_name: str, cache_dir: str) -> str:
    """Inspect Hugging Face dataset README frontmatter for license information."""
    from huggingface_hub import hf_hub_download

    readme_path = hf_hub_download(dataset_name, "README.md", repo_type="dataset", cache_dir=cache_dir)
    text = Path(readme_path).read_text(encoding="utf-8", errors="replace")
    match = re.search(r"^license:\s*(.+)$", text, flags=re.MULTILINE)
    license_str = match.group(1).strip() if match else "See dataset card on Hugging Face"
    print(f"Dataset: {dataset_name}", flush=True)
    print(f"License (from dataset card): {license_str}", flush=True)
    return license_str


def _download_range(url: str, dest: Path, num_bytes: int, workers: int = 6) -> None:
    """Download the first `num_bytes` of `url` into `dest` using parallel HTTP Range requests."""
    existing = dest.stat().st_size if dest.exists() else 0
    if existing >= num_bytes:
        print(f"Using cached slice: {dest} ({existing / 1e6:.2f} MB)", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Download remaining [existing, num_bytes) in parallel chunks
    remaining = num_bytes - existing
    chunk_size = max(1, (remaining + workers - 1) // workers)
    ranges: list[tuple[int, int, int, Path]] = []
    start = existing
    idx = 0
    while start < num_bytes:
        end = min(num_bytes - 1, start + chunk_size - 1)
        part_path = dest.with_suffix(f".part{idx}")
        ranges.append((idx, start, end, part_path))
        start = end + 1
        idx += 1

    print(f"Downloading {remaining / 1e6:.1f} MB in {len(ranges)} parallel chunks to {dest}...", flush=True)

    def _fetch(item: tuple[int, int, int, Path]) -> Path:
        _, s, e, p = item
        expected = e - s + 1
        if p.exists() and p.stat().st_size == expected:
            return p
        cmd = ["curl.exe", "-L", "-f", "-s", "-S", "-r", f"{s}-{e}", "-o", str(p), url]
        subprocess.run(cmd, check=True)
        return p

    with ThreadPoolExecutor(max_workers=workers) as ex:
        part_paths = list(ex.map(_fetch, ranges))

    mode = "ab" if existing > 0 else "wb"
    with open(dest, mode) as out_f:
        for p in part_paths:
            out_f.write(p.read_bytes())
            p.unlink(missing_ok=True)
    print(f"Downloaded total {dest.stat().st_size / 1e6:.2f} MB", flush=True)


def _split_endoftext(raw_path: Path) -> list[str]:
    """Split a TinyStories raw text slice on `<|endoftext|>`, dropping the final partial story."""
    raw = raw_path.read_text(encoding="utf-8", errors="replace")
    parts = raw.split("<|endoftext|>")
    # Drop the last element in case the byte-range cut mid-story
    if len(parts) > 1:
        parts = parts[:-1]
    return parts


def _clean_split(
    texts: Iterable[str],
    max_items: int,
    min_chars: int,
    max_chars: int,
    desc: str,
) -> list[str]:
    cleaned: list[str] = []
    for raw in tqdm(texts, desc=desc, leave=False):
        story = clean_story(raw, min_chars=min_chars, max_chars=max_chars)
        if story is not None:
            cleaned.append(story)
            if len(cleaned) >= max_items:
                break
    return cleaned


def prepare_text_splits(cfg: Config, force: bool = False) -> dict[str, Path]:
    """Download TinyStories subset, check license, clean, and save train/val/test JSONL splits."""
    out_dir = Path(cfg.data.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": out_dir / "train.jsonl",
        "val": out_dir / "val.jsonl",
        "test": out_dir / "test.jsonl",
        "meta": out_dir / "metadata.json",
    }

    if not force and all(p.exists() for p in paths.values()):
        print(f"Using cached cleaned splits in {out_dir}")
        return paths

    cache_dir = str(Path(cfg.data.hf_cache_dir).resolve())
    os.makedirs(cache_dir, exist_ok=True)
    os.environ["HF_HOME"] = cache_dir
    os.environ["HF_DATASETS_CACHE"] = cache_dir
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    from datasets import Dataset

    license_str = check_dataset_license(cfg.data.dataset_name, cache_dir=cache_dir)

    base_url = f"https://huggingface.co/datasets/{cfg.data.dataset_name}/resolve/main"
    train_raw_path = Path(cache_dir) / "TinyStories-train-slice.txt"
    val_raw_path = Path(cache_dir) / "TinyStories-valid-slice.txt"

    _download_range(f"{base_url}/TinyStories-train.txt", train_raw_path, cfg.data.train_bytes)
    _download_range(f"{base_url}/TinyStories-valid.txt", val_raw_path, cfg.data.val_bytes)

    ds_train = Dataset.from_dict({"text": _split_endoftext(train_raw_path)})
    ds_val = Dataset.from_dict({"text": _split_endoftext(val_raw_path)})

    rng = random.Random(cfg.data.seed)
    train_indices = list(range(len(ds_train)))
    rng.shuffle(train_indices)
    train_stories = _clean_split(
        (ds_train[i]["text"] for i in train_indices),
        max_items=cfg.data.max_train_stories,
        min_chars=cfg.data.min_chars,
        max_chars=cfg.data.max_chars,
        desc="Cleaning train",
    )

    val_indices = list(range(len(ds_val)))
    rng.shuffle(val_indices)
    needed_eval = cfg.data.max_val_stories + cfg.data.max_test_stories
    eval_stories = _clean_split(
        (ds_val[i]["text"] for i in val_indices),
        max_items=needed_eval,
        min_chars=cfg.data.min_chars,
        max_chars=cfg.data.max_chars,
        desc="Cleaning val/test",
    )

    val_stories = eval_stories[: cfg.data.max_val_stories]
    test_stories = eval_stories[cfg.data.max_val_stories : cfg.data.max_val_stories + cfg.data.max_test_stories]

    for split_name, stories in [("train", train_stories), ("val", val_stories), ("test", test_stories)]:
        with open(paths[split_name], "w", encoding="utf-8") as f:
            for s in stories:
                f.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")

    meta = {
        "dataset_name": cfg.data.dataset_name,
        "license": license_str,
        "counts": {
            "train": len(train_stories),
            "val": len(val_stories),
            "test": len(test_stories),
        },
        "seed": cfg.data.seed,
    }
    with open(paths["meta"], "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved splits -> train: {len(train_stories)}, val: {len(val_stories)}, test: {len(test_stories)}", flush=True)
    return paths


def iter_jsonl_texts(path: str | Path, limit: int | None = None) -> list[str]:
    """Read stories from a JSONL split file."""
    texts: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            texts.append(json.loads(line)["text"])
    return texts


def cache_tokenized_splits(cfg: Config, tokenizer, force: bool = False) -> dict[str, Path]:
    """Encode train/val/test JSONL splits into uint16 .bin files for fast memory-mapped loading."""
    out_dir = Path(cfg.data.processed_dir)
    bin_paths = {
        "train": out_dir / "train.bin",
        "val": out_dir / "val.bin",
        "test": out_dir / "test.bin",
    }

    if not force and all(p.exists() for p in bin_paths.values()):
        print(f"Using cached tokenized binaries in {out_dir}")
        return bin_paths

    eos_id = tokenizer.eos_id
    for split in ("train", "val", "test"):
        jsonl_path = out_dir / f"{split}.jsonl"
        texts = iter_jsonl_texts(jsonl_path)
        all_ids: list[int] = []
        for text in tqdm(texts, desc=f"Tokenizing {split}", leave=False):
            all_ids.extend(tokenizer.encode(text))
            all_ids.append(eos_id)
        arr = np.array(all_ids, dtype=np.uint16)
        arr.tofile(bin_paths[split])
        print(f"Cached {split}.bin: {len(arr):,} tokens ({bin_paths[split].stat().st_size / 1e6:.2f} MB)")

    return bin_paths


def _story_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def verify_no_duplicates(processed_dir: str | Path) -> dict[str, int]:
    """Check for duplicate stories within and across train, val, and test JSONL splits."""
    out_dir = Path(processed_dir)
    sets: dict[str, set[str]] = {}
    counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        texts = iter_jsonl_texts(out_dir / f"{split}.jsonl")
        counts[split] = len(texts)
        sets[split] = {_story_hash(t) for t in texts}

    report = {
        "train_count": counts["train"],
        "train_unique": len(sets["train"]),
        "val_count": counts["val"],
        "val_unique": len(sets["val"]),
        "test_count": counts["test"],
        "test_unique": len(sets["test"]),
        "train_val_overlap": len(sets["train"] & sets["val"]),
        "train_test_overlap": len(sets["train"] & sets["test"]),
        "val_test_overlap": len(sets["val"] & sets["test"]),
    }
    print("Duplicate check:", json.dumps(report, indent=2), flush=True)
    return report


def expand_train_split(cfg: Config) -> Path:
    """Expand train.jsonl from the larger train slice while keeping val/test and deduping."""
    out_dir = Path(cfg.data.processed_dir)
    cache_dir = str(Path(cfg.data.hf_cache_dir).resolve())
    base_url = f"https://huggingface.co/datasets/{cfg.data.dataset_name}/resolve/main"
    train_raw_path = Path(cache_dir) / "TinyStories-train-slice.txt"

    _download_range(f"{base_url}/TinyStories-train.txt", train_raw_path, cfg.data.train_bytes)

    val_texts = iter_jsonl_texts(out_dir / "val.jsonl")
    test_texts = iter_jsonl_texts(out_dir / "test.jsonl")
    forbidden = {_story_hash(t) for t in val_texts} | {_story_hash(t) for t in test_texts}

    raw_stories = _split_endoftext(train_raw_path)
    rng = random.Random(cfg.data.seed)
    rng.shuffle(raw_stories)

    train_stories: list[str] = []
    seen = set(forbidden)
    for raw in tqdm(raw_stories, desc="Cleaning & deduping train", leave=False):
        story = clean_story(raw, min_chars=cfg.data.min_chars, max_chars=cfg.data.max_chars)
        if story is None:
            continue
        h = _story_hash(story)
        if h in seen:
            continue
        seen.add(h)
        train_stories.append(story)
        if len(train_stories) >= cfg.data.max_train_stories:
            break

    train_path = out_dir / "train.jsonl"
    with open(train_path, "w", encoding="utf-8") as f:
        for s in train_stories:
            f.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")

    print(f"Updated train.jsonl with {len(train_stories):,} deduplicated stories", flush=True)
    return train_path


if __name__ == "__main__":
    import argparse
    from tiny_gpt.config import load_config

    parser = argparse.ArgumentParser(description="Prepare TinyStories splits.")
    parser.add_argument("--expand-train", action="store_true", help="Expand train split to ~200MB & dedup")
    parser.add_argument("--check-dups", action="store_true", help="Check for duplicate stories across splits")
    args = parser.parse_args()

    cfg = load_config()
    if args.expand_train:
        expand_train_split(cfg)
        verify_no_duplicates(cfg.data.processed_dir)
    elif args.check_dups:
        verify_no_duplicates(cfg.data.processed_dir)
    else:
        prepare_text_splits(cfg)
