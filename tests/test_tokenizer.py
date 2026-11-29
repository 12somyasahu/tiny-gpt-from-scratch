"""Unit tests for the from-scratch BPE tokenizer."""

from tiny_gpt.tokenizer import BPETokenizer


def test_bpe_train_encode_decode_roundtrip() -> None:
    corpus = [
        "Once upon a time, there was a little cat.",
        "The little cat liked to play in the sun.",
        "One day, the little cat found a red ball.",
        "The cat played with the red ball all day long.",
    ]
    tok = BPETokenizer(vocab_size=320)
    tok.train(corpus, vocab_size=320, verbose=False)

    assert len(tok.vocab) <= 320
    sample = "Once upon a time, the little cat found a ball!"
    ids = tok.encode(sample)
    assert len(ids) > 0
    assert len(ids) < len(sample.encode("utf-8"))  # BPE actually compressed it
    assert tok.decode(ids) == sample


def test_bpe_special_eos_and_save_load(tmp_path) -> None:
    tok = BPETokenizer(vocab_size=300)
    tok.train(["hello world hello world", "small story about a dog"], vocab_size=300, verbose=False)

    text = f"hello{tok.eos_token}dog"
    ids = tok.encode(text)
    assert tok.eos_id in ids
    assert tok.decode(ids) == text
    assert tok.decode(ids, skip_special_tokens=True) == "hellodog"

    save_file = tmp_path / "tokenizer.json"
    tok.save(save_file)
    loaded = BPETokenizer.load(save_file)
    assert loaded.encode(text) == ids
    assert loaded.decode(ids) == text
