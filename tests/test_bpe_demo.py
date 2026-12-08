import pytest

from llm.tokenization.bpe_demo import decode_demo, encode_demo_piece, train_demo_bpe


@pytest.fixture
def classroom():
    return train_demo_bpe({tuple("low"): 3, tuple(" low"): 2, tuple(" lower"): 2, tuple(" lowest"): 1}, list(" elorstw"), 14)


def test_six_classroom_rounds_and_complete_counts(classroom):
    assert classroom["merges"] == [("l", "o"), ("lo", "w"), (" ", "low"), (" low", "e"), (" lowe", "r"), ("s", "t")]
    assert [step["new_id"] for step in classroom["history"]] == list(range(8, 14))
    assert [step["actual_merges"] for step in classroom["history"]] == [8, 8, 5, 3, 2, 1]
    assert [step["symbol_count"] for step in classroom["history"]] == [28, 20, 15, 12, 10, 9]
    assert classroom["initial_symbol_count"] == 36
    assert classroom["final_symbol_count"] == 9
    assert classroom["stop_reason"] == "target_vocab_size"
    assert classroom["history"][0]["pair_frequencies"] == {("l", "o"): 8, ("o", "w"): 8, (" ", "l"): 5, ("w", "e"): 3, ("e", "r"): 2, ("e", "s"): 1, ("s", "t"): 1}
    previous_count = 36
    for step in classroom["history"]:
        assert previous_count - step["actual_merges"] == step["symbol_count"]
        assert sum(len(piece) * frequency for piece, frequency in step["pieces"].items()) == step["symbol_count"]
        assert max(step["pair_frequencies"].values()) == step["pair_frequency"]
        previous_count = step["symbol_count"]
    assert " " in classroom["vocab"]
    assert "␣" not in classroom["vocab"]


@pytest.mark.parametrize(("pieces", "expected", "text"), [
    (["low", " lowest", " lower"], [9, 11, 13, 12], "low lowest lower"),
    (["low", " west"], [9, 0, 7, 1, 13], "low west"),
    (["lowest"], [9, 1, 13], "lowest"),
    ([""], [], ""),
])
def test_classroom_encoding_and_roundtrip(classroom, pieces, expected, text):
    ids = [token_id for piece in pieces for token_id in encode_demo_piece(piece, classroom["vocab"], classroom["merges"])]
    assert ids == expected
    assert decode_demo(ids, classroom["vocab"]) == text


def test_overlapping_frequency_differs_from_actual_merges():
    result = train_demo_bpe({tuple("aaaa"): 3}, ["a"], 2)
    step = result["history"][0]
    assert step["pair_frequency"] == 9
    assert step["actual_merges"] == 6
    assert step["pieces"] == {("aa", "aa"): 3}
    assert step["symbol_count"] == 6


def test_tie_uses_token_id_pair_and_never_crosses_pieces():
    result = train_demo_bpe({tuple("ab"): 1, tuple("ba"): 1}, ["b", "a"], 3)
    assert result["merges"] == [("b", "a")]
    assert result["history"][0]["pair_frequencies"] == {("b", "a"): 1, ("a", "b"): 1}


@pytest.mark.parametrize(("pieces", "target", "minimum", "reason"), [
    ({tuple("ab"): 1}, 2, 1, "target_vocab_size"),
    ({("a",): 2, ("b",): 3}, 8, 1, "no_pairs"),
    ({tuple("ab"): 1}, 8, 2, "min_frequency"),
    ({}, 8, 1, "no_pairs"),
])
def test_stop_conditions(pieces, target, minimum, reason):
    assert train_demo_bpe(pieces, ["a", "b"], target, minimum)["stop_reason"] == reason


def test_encoding_uses_rank_not_longest_match():
    vocab = {"a": 0, "b": 1, "c": 2, "bc": 3, "ab": 4}
    assert encode_demo_piece("abc", vocab, [("b", "c"), ("a", "b")]) == [0, 3]


def test_unknown_base_character_and_unknown_id_raise(classroom):
    with pytest.raises(ValueError, match="unknown base"):
        encode_demo_piece("x", classroom["vocab"], classroom["merges"])
    with pytest.raises(ValueError, match="unknown token ID"):
        decode_demo([100], classroom["vocab"])
    with pytest.raises(ValueError, match="known base"):
        train_demo_bpe({("x",): 1}, ["a"], 3)


@pytest.mark.parametrize(("vocab", "target", "minimum", "pieces"), [
    (["a", "a"], 3, 1, {}), (["aa"], 3, 1, {}),
    (["a"], 0, 1, {}), (["a"], 3, 0, {}),
    (["a"], 3, 1, {("a",): 0}),
])
def test_invalid_training_inputs(vocab, target, minimum, pieces):
    with pytest.raises(ValueError):
        train_demo_bpe(pieces, vocab, target, minimum)
