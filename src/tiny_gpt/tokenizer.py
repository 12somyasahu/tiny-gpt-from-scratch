"""From-scratch byte-level BPE tokenizer with fast incremental training and cached encoding."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re


# Splits text into word-like chunks (keeping leading space), numbers, punctuation, or whitespace.
PRETOKEN_RE = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")
EOS_TOKEN = "<|endoftext|>"


def _merge_tuple(seq: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Replace all non-overlapping occurrences of `pair` in `seq` with `new_id`."""
    out: list[int] = []
    i = 0
    n = len(seq)
    a, b = pair
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    """Byte-level Byte Pair Encoding (BPE) tokenizer implemented from scratch."""

    def __init__(
        self,
        merges: dict[tuple[int, int], int] | None = None,
        vocab_size: int = 4096,
    ) -> None:
        self.eos_token = EOS_TOKEN
        self.eos_id = 256
        self.vocab_size = vocab_size
        self.merges: dict[tuple[int, int], int] = merges or {}
        # Build token-id -> bytes lookup for decoding
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.vocab[self.eos_id] = self.eos_token.encode("utf-8")
        for (a, b), new_id in sorted(self.merges.items(), key=lambda kv: kv[1]):
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        self._chunk_cache: dict[bytes, tuple[int, ...]] = {}

    def train(self, texts: list[str], vocab_size: int = 4096, verbose: bool = True) -> None:
        """Train BPE merges on a list of texts using incremental pair-frequency updates."""
        if vocab_size < 257:
            raise ValueError("vocab_size must be at least 257 (256 bytes + <|endoftext|>).")

        self.vocab_size = vocab_size
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.vocab[self.eos_id] = self.eos_token.encode("utf-8")
        self._chunk_cache.clear()

        # 1. Pre-tokenize into unique byte chunks with their corpus frequencies
        chunk_counts: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            for chunk in PRETOKEN_RE.findall(text):
                b = tuple(chunk.encode("utf-8"))
                if len(b) > 0:
                    chunk_counts[b] += 1

        # Represent words as a list for fast in-place updates
        words: list[tuple[int, ...]] = list(chunk_counts.keys())
        freqs: list[int] = [chunk_counts[w] for w in words]

        # 2. Build initial pair frequencies and inverted index: pair -> set of word indices
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for idx, (w, freq) in enumerate(zip(words, freqs)):
            for i in range(len(w) - 1):
                p = (w[i], w[i + 1])
                pair_counts[p] += freq
                pair_to_words[p].add(idx)

        num_merges = vocab_size - 257
        for step in range(num_merges):
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break

            new_id = 257 + step
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            affected_indices = list(pair_to_words.get(best_pair, ()))
            for idx in affected_indices:
                old_w = words[idx]
                freq = freqs[idx]
                # Remove old pairs for this word
                for i in range(len(old_w) - 1):
                    p = (old_w[i], old_w[i + 1])
                    pair_counts[p] -= freq
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
                    pair_to_words[p].discard(idx)

                new_w = _merge_tuple(old_w, best_pair, new_id)
                words[idx] = new_w

                # Add new pairs for this word
                for i in range(len(new_w) - 1):
                    p = (new_w[i], new_w[i + 1])
                    pair_counts[p] += freq
                    pair_to_words[p].add(idx)

            pair_to_words.pop(best_pair, None)

        if verbose:
            print(f"Trained BPE tokenizer: {len(self.merges)} merges, vocab size = {len(self.vocab)}")

    def _encode_chunk(self, chunk_bytes: bytes) -> tuple[int, ...]:
        cached = self._chunk_cache.get(chunk_bytes)
        if cached is not None:
            return cached

        ids = tuple(chunk_bytes)
        if len(ids) >= 2 and self.merges:
            while len(ids) >= 2:
                # Find the earliest-learned (lowest rank ID) mergeable pair in `ids`
                best_pair: tuple[int, int] | None = None
                best_rank = float("inf")
                for i in range(len(ids) - 1):
                    p = (ids[i], ids[i + 1])
                    rank = self.merges.get(p)
                    if rank is not None and rank < best_rank:
                        best_rank = rank
                        best_pair = p
                if best_pair is None:
                    break
                ids = _merge_tuple(ids, best_pair, int(best_rank))

        if len(self._chunk_cache) < 100_000:
            self._chunk_cache[chunk_bytes] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        """Encode a string into a list of token IDs."""
        if not text:
            return []
        tokens: list[int] = []
        parts = text.split(self.eos_token)
        for part_idx, part in enumerate(parts):
            if part:
                for chunk in PRETOKEN_RE.findall(part):
                    tokens.extend(self._encode_chunk(chunk.encode("utf-8")))
            if part_idx < len(parts) - 1:
                tokens.append(self.eos_id)
        return tokens

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        """Decode a list of token IDs back into a UTF-8 string."""
        raw_bytes = bytearray()
        for idx in ids:
            if skip_special_tokens and idx == self.eos_id:
                continue
            raw_bytes.extend(self.vocab.get(int(idx), b""))
        return raw_bytes.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        """Save tokenizer merges and config to JSON."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocab_size": self.vocab_size,
            "eos_id": self.eos_id,
            "eos_token": self.eos_token,
            "merges": [[a, b, new_id] for (a, b), new_id in sorted(self.merges.items(), key=lambda kv: kv[1])],
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        """Load tokenizer merges and config from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        merges = {(int(a), int(b)): int(new_id) for a, b, new_id in payload["merges"]}
        return cls(merges=merges, vocab_size=int(payload["vocab_size"]))


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import numpy as np
    from tqdm import tqdm
    from tiny_gpt.config import load_config
    from tiny_gpt.data import cache_tokenized_splits, iter_jsonl_texts, prepare_text_splits

    parser = argparse.ArgumentParser(description="Train or run BPE tokenizer.")
    parser.add_argument("--retokenize-train", action="store_true", help="Keep existing tokenizer/val/test and re-tokenize train.jsonl")
    args = parser.parse_args()

    cfg = load_config()
    if args.retokenize_train:
        tok = BPETokenizer.load(cfg.tokenizer.save_path)
        train_texts = iter_jsonl_texts(Path(cfg.data.processed_dir) / "train.jsonl")
        all_ids: list[int] = []
        for text in tqdm(train_texts, desc="Re-tokenizing train", leave=False):
            all_ids.extend(tok.encode(text))
            all_ids.append(tok.eos_id)
        out_bin = Path(cfg.data.processed_dir) / "train.bin"
        arr = np.array(all_ids, dtype=np.uint16)
        arr.tofile(out_bin)
        print(f"Re-cached train.bin: {len(arr):,} tokens ({out_bin.stat().st_size / 1e6:.2f} MB)")
    else:
        splits = prepare_text_splits(cfg)
        train_texts = iter_jsonl_texts(splits["train"], limit=cfg.tokenizer.train_max_stories)
        tok = BPETokenizer(vocab_size=cfg.tokenizer.vocab_size)
        tok.train(train_texts, vocab_size=cfg.tokenizer.vocab_size)
        tok.save(cfg.tokenizer.save_path)
        print(f"Saved tokenizer to {cfg.tokenizer.save_path}")
        cache_tokenized_splits(cfg, tok)
