"""Byte coverage, unchanged text, explicit controls and frozen serialization."""

import json

import pytest
from tokenizers import pre_tokenizers

from llm.tokenization.tokenizer import BPETokenizer, SPECIAL_TOKENS


@pytest.fixture
def tokenizer():
    return BPETokenizer.train(["Hello, world! " * 5, "A little story. " * 4], vocab_size=320,
                              min_frequency=2, special_tokens=SPECIAL_TOKENS, show_progress=False)


@pytest.mark.parametrize("text", ["Hello, world!", "  leading and trailing  ", "a\n\nb\t",
                                    "\u91cf\u5b50\u8ba1\u7b97", "\u00e9", "e\u0301", "\U0001f600", "", " \t\n"])
def test_roundtrip_preserves_exact_unicode_and_whitespace(tokenizer, text):
    ids = tokenizer.encode(text)
    assert not tokenizer.special_token_ids.intersection(ids)
    assert tokenizer.decode(ids, skip_special_tokens=False) == text


def test_all_base_bytes_and_special_ids(tokenizer):
    vocab = tokenizer.get_vocab()
    assert set(pre_tokenizers.ByteLevel.alphabet()) <= vocab.keys()
    assert len(tokenizer.base_byte_ids) == 256
    assert [tokenizer.token_to_id(token) for token in SPECIAL_TOKENS] == list(range(5))
    assert tokenizer.vocab_size == len(vocab)
    assert tokenizer.decode([1, 2]) == "<bos><eos>"
    assert tokenizer.decode([1, 2], skip_special_tokens=True) == ""


def test_batch_matches_single_and_state_is_frozen(tokenizer):
    texts = ["Text", "", "\u00e9", "\u91cf\u5b50", " a\nb\t "]
    before = tokenizer.fingerprint()
    assert tokenizer.encode_batch(texts) == [tokenizer.encode(text) for text in texts]
    assert tokenizer.encode_batch([]) == []
    assert tokenizer.fingerprint() == before
    vocab = tokenizer.get_vocab()
    vocab["fake"] = 100000
    assert tokenizer.token_to_id("fake") is None
    assert not hasattr(tokenizer, "add_tokens")


def test_save_reload_and_exports(tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    reloaded = BPETokenizer.load(path)
    assert reloaded.fingerprint() == tokenizer.fingerprint()
    assert reloaded.encode("New unseen \U0001f600 text") == tokenizer.encode("New unseen \U0001f600 text")
    assert all((tmp_path / name).is_file() for name in ("vocab.json", "merges.txt", "special_tokens.json"))
    specials = json.loads((tmp_path / "special_tokens.json").read_text())
    assert specials["EOS"] == {"token": "<eos>", "id": 2}
    model = json.loads(path.read_text(encoding="utf-8"))["model"]
    assert reloaded.model_details()["merge_count"] == len(model["merges"])
    with pytest.raises(FileExistsError):
        tokenizer.save(path)


@pytest.mark.parametrize("special", SPECIAL_TOKENS)
def test_reserved_literals_rejected_in_all_body_paths(tokenizer, special):
    with pytest.raises(ValueError, match="reserved"):
        tokenizer.encode(f"literal {special}")
    with pytest.raises(ValueError, match="Input 2"):
        tokenizer.encode_batch(["okay", special])
    with pytest.raises(ValueError, match="reserved"):
        BPETokenizer.train(["okay", special], vocab_size=280, min_frequency=2,
                           special_tokens=SPECIAL_TOKENS, show_progress=False)


def test_training_stops_below_target_without_padding_vocabulary():
    model = BPETokenizer.train([["ab", "ab"], ["ab"]], vocab_size=8192,
                              min_frequency=2, special_tokens=SPECIAL_TOKENS, show_progress=False)
    assert 261 <= model.vocab_size < 8192
    assert model.decode(model.encode("\u91cf\u5b50\U0001f600")) == "\u91cf\u5b50\U0001f600"


@pytest.mark.parametrize("texts", [[], ["", ""], [[]]])
def test_empty_training_rejected(texts):
    with pytest.raises(ValueError, match="empty"):
        BPETokenizer.train(texts, vocab_size=280, min_frequency=2,
                           special_tokens=SPECIAL_TOKENS, show_progress=False)


def test_incompatible_saved_pipeline_is_rejected(tokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    value["pre_tokenizer"]["add_prefix_space"] = True
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="pipeline"):
        BPETokenizer.load(path)


def test_unpaired_surrogate_is_not_silently_replaced(tokenizer):
    with pytest.raises(ValueError, match="Unicode"):
        tokenizer.encode("\ud800")


@pytest.mark.parametrize("field,value", [
    ("continuing_subword_prefix", "##"), ("end_of_word_suffix", "</w>"),
    ("byte_fallback", True), ("ignore_merges", True), ("fuse_unk", True),
])
def test_nonstandard_bpe_flags_are_rejected_on_load(tokenizer, tmp_path, field, value):
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    state = json.loads(path.read_text(encoding="utf-8"))
    state["model"][field] = value
    path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="pipeline"):
        BPETokenizer.load(path)
