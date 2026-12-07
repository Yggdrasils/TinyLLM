"""Statistics checks using independently hand-computed small corpora."""

from collections import Counter
import json
import math

import pytest

from llm.data.statistics import CorpusStatistics


def test_hand_computed_statistics():
    stats = CorpusStatistics()
    for text in ["banana", "apple", "cat"]:
        stats.update(text)
    result = stats.finalize()

    assert result["document_count"] == 3
    assert result["total_characters"] == 14
    assert result["total_utf8_bytes"] == 14
    assert result["total_words"] == 3
    assert stats.lengths == [6, 5, 3]
    assert stats.character_counts == Counter({"a": 5, "n": 2, "p": 2, "b": 1, "l": 1, "e": 1, "c": 1, "t": 1})
    assert result["length"]["min"] == 3
    assert result["length"]["max"] == 6
    assert result["length"]["mean"] == pytest.approx(14 / 3)
    assert result["length"]["variance"] == pytest.approx(14 / 9)
    assert result["length"]["std"] == pytest.approx(math.sqrt(14 / 9))
    assert result["length"]["percentiles"] == pytest.approx({"p25": 4, "p50": 5, "p75": 5.5, "p90": 5.8, "p95": 5.9, "p99": 5.98})
    expected_entropy = -(5 / 14 * math.log2(5 / 14) + 2 * (2 / 14 * math.log2(2 / 14)) + 5 * (1 / 14 * math.log2(1 / 14)))
    assert result["characters"]["entropy_bits"] == pytest.approx(expected_entropy)
    assert result["characters"]["unique_count"] == 8
    assert result["characters"]["top"][0] == {"character": "a", "count": 5, "frequency": 5 / 14}
    assert stats.pair_counts == Counter({("a", "n"): 2, ("n", "a"): 2, ("b", "a"): 1, ("a", "p"): 1, ("p", "p"): 1, ("p", "l"): 1, ("l", "e"): 1, ("c", "a"): 1, ("a", "t"): 1})
    assert result["character_pairs"]["total"] == 11
    assert result["character_pairs"]["unique_count"] == 9
    json.dumps(result, allow_nan=False)


def test_pairs_do_not_cross_document_boundaries():
    stats = CorpusStatistics()
    stats.update("ab")
    stats.update("cd")
    stats.update("")
    assert stats.pair_counts == Counter({("a", "b"): 1, ("c", "d"): 1})
    assert stats.finalize()["document_count"] == 3


def test_unicode_lengths_bytes_and_words_are_distinct():
    stats = CorpusStatistics()
    stats.update("猫 🐈\nhi\tthere")
    result = stats.finalize()
    assert result["total_characters"] == 12
    assert result["total_utf8_bytes"] == 17
    assert result["total_words"] == 4
    assert stats.character_counts["🐈"] == 1


def test_empty_corpus_has_no_nan_or_infinite_statistics():
    result = CorpusStatistics().finalize()
    assert result["document_count"] == result["total_characters"] == 0
    assert result["length"]["mean"] is None
    assert result["length"]["min"] is None
    assert all(value is None for value in result["length"]["percentiles"].values())
    assert result["characters"]["entropy_bits"] is None
    assert result["characters"]["top"] == []
    assert result["character_pairs"]["total"] == 0
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("characters,pairs", [(False, False), (True, False), (False, True)])
def test_frequency_switches_are_independent(characters, pairs):
    stats = CorpusStatistics(count_characters=characters, count_character_pairs=pairs)
    stats.update("aba")
    result = stats.finalize()
    assert (result["characters"] is not None) == characters
    assert (result["character_pairs"] is not None) == pairs
    assert bool(stats.character_counts) == characters
    assert bool(stats.pair_counts) == pairs
    assert result["total_characters"] == 3


def test_top_k_does_not_change_entropy_or_frequencies_and_ties_are_stable():
    first, second = CorpusStatistics(), CorpusStatistics()
    for text in ["bb", "aa", "c"]:
        first.update(text)
    for text in ["c", "aa", "bb"]:
        second.update(text)
    limited = first.finalize(top_k=1)
    full = first.finalize(top_k=10)
    assert limited["characters"]["entropy_bits"] == full["characters"]["entropy_bits"]
    assert limited["characters"]["top"] == [{"character": "a", "count": 2, "frequency": 0.4}]
    reordered = second.finalize(top_k=10)
    assert full["characters"] == reordered["characters"]
    assert full["character_pairs"] == reordered["character_pairs"]
    assert full == first.finalize(top_k=10)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_invalid_top_k_is_rejected(top_k):
    with pytest.raises(ValueError, match="positive integer"):
        CorpusStatistics().finalize(top_k=top_k)
