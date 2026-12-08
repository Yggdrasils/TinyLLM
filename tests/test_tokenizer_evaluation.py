"""Hand-computed tokenizer metrics independent of any learned BPE merges."""

from collections.abc import Iterator
import json
import math

import pytest

from llm.tokenization import evaluation


class FixedTokenizer:
    def __init__(self) -> None:
        self.special_token_ids = {0, 1, 2, 3, 4}
        self.base_byte_ids = {5, 6}
        self.vocab_size = 8
        self.vocab = {f"token_{index}": index for index in range(8)}
        self.encodings = {"ab": [5, 6], "a": [5], "": []}
        self.decodings = {(5, 6): "ab", (5,): "a", (): ""}
        self.encode_calls: list[list[str]] = []
        self.decode_calls = 0
        self.version = "frozen"

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocab)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        self.encode_calls.append(list(texts))
        return [list(self.encodings[text]) for text in texts]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        assert skip_special_tokens is False
        self.decode_calls += 1
        return self.decodings[tuple(ids)]

    def fingerprint(self) -> str:
        return self.version


def evaluate(tokenizer=None, texts=None, **overrides):
    return evaluation.evaluate_tokenizer(
        tokenizer or FixedTokenizer(),
        ["ab", "a"] if texts is None else texts,
        batch_size=overrides.pop("batch_size", 1),
        context_lengths=overrides.pop("context_lengths", [2, 3]),
        rare_thresholds=overrides.pop("rare_thresholds", [1, 2, 3]),
        **overrides,
    )


def test_hand_computed_metrics_and_eos_boundaries():
    result = evaluate()
    entropy = -(2 / 3 * math.log2(2 / 3) + 1 / 3 * math.log2(1 / 3))
    assert result["document_count"] == 2
    assert result["actual_vocab_size"] == 8
    assert result["ordinary_vocab_size"] == 3
    assert result["special_token_ids"] == [0, 1, 2, 3, 4]
    assert result["total_characters"] == result["total_utf8_bytes"] == 3
    assert result["total_tokens"] == 3
    assert result["total_tokens_with_eos"] == 5
    assert result["bytes_per_token"] == result["characters_per_token"] == 1
    assert result["byte_sequence_reduction"] == 0
    assert result["token_counts"] == [0, 0, 0, 0, 0, 2, 1, 0]
    assert result["entropy_bits"] == pytest.approx(entropy)
    assert result["effective_vocab_size"] == pytest.approx(2**entropy)
    assert result["unigram_bits_per_byte"] == pytest.approx(entropy)
    assert result["unigram_nll_nats"] == pytest.approx(entropy * math.log(2))
    assert result["vocab_utilization"] == pytest.approx(2 / 3)
    assert result["zero_frequency_count"] == 1
    assert result["rare_ratios"] == pytest.approx({"rare_lt_1": 1 / 3, "rare_lt_2": 2 / 3, "rare_lt_3": 1})
    assert result["lengths"] == [2, 1]
    assert result["lengths_with_eos"] == [3, 2]
    assert result["length"]["mean"] == 1.5
    assert result["length"]["std"] == 0.5
    assert result["length"]["min"] == 1
    assert result["length"]["max"] == 2
    assert result["length"]["percentiles"] == pytest.approx({"p25": 1.25, "p50": 1.5, "p75": 1.75, "p90": 1.9, "p95": 1.95, "p99": 1.99})
    assert result["length_with_eos"]["mean"] == 2.5
    assert result["length_with_eos"]["std"] == 0.5
    assert result["context_coverage"] == {"2": {"coverage": 0.5, "exceeding_documents": 1}, "3": {"coverage": 1, "exceeding_documents": 0}}
    assert result["roundtrip_accuracy"] == 1
    assert result["roundtrip_documents"] == 2
    assert result["category_statistics"] == {
        "base_byte": {"vocab_size": 2, "used_count": 2, "zero_frequency_count": 0, "vocab_utilization": 1},
        "merged": {"vocab_size": 1, "used_count": 0, "zero_frequency_count": 1, "vocab_utilization": 0},
    }
    json.dumps(result, allow_nan=False)


def test_batches_are_bounded_and_iterator_is_consumed_once():
    tokenizer = FixedTokenizer()
    visits = []

    def texts() -> Iterator[str]:
        for text in ["ab", "a", "", "ab", "a"]:
            visits.append(text)
            yield text

    result = evaluate(tokenizer, texts(), batch_size=2)
    assert tokenizer.encode_calls == [["ab", "a"], ["", "ab"], ["a"]]
    assert visits == ["ab", "a", "", "ab", "a"]
    assert result["lengths"] == [2, 1, 0, 2, 1]
    assert result["total_tokens_with_eos"] == 11


def test_utf8_efficiency_uses_global_totals_and_excludes_eos():
    tokenizer = FixedTokenizer()
    tokenizer.encodings["猫"] = [6]
    tokenizer.decodings[(6,)] = "猫"
    result = evaluate(tokenizer, ["ab", "猫"])
    assert result["total_utf8_bytes"] == 5
    assert result["total_characters"] == 3
    assert result["total_tokens"] == 3
    assert result["bytes_per_token"] == pytest.approx(5 / 3)
    assert result["characters_per_token"] == 1
    assert result["byte_sequence_reduction"] == pytest.approx(0.4)
    assert result["unigram_bits_per_byte"] == pytest.approx(result["entropy_bits"] * 3 / 5)


def test_roundtrip_failure_reports_document_position():
    tokenizer = FixedTokenizer()
    tokenizer.decodings[(5,)] = "bad"
    with pytest.raises(ValueError, match="roundtrip failed at document 2"):
        evaluate(tokenizer, batch_size=1)


def test_disabled_roundtrip_has_null_accuracy_and_never_decodes():
    tokenizer = FixedTokenizer()
    tokenizer.decodings.clear()
    result = evaluate(tokenizer, verify_roundtrip=False)
    assert tokenizer.decode_calls == 0
    assert result["roundtrip_accuracy"] is None
    assert result["roundtrip_documents"] == 0


@pytest.mark.parametrize("ids", [[-1], [8], [1.5]])
def test_out_of_range_and_noninteger_ids_are_rejected(ids):
    tokenizer = FixedTokenizer()
    tokenizer.encodings["a"] = ids
    with pytest.raises(ValueError, match="Invalid token ID"):
        evaluate(tokenizer, ["a"], verify_roundtrip=False)


def test_special_ids_cannot_be_counted_as_body_tokens():
    tokenizer = FixedTokenizer()
    tokenizer.encodings["a"] = [2, 5]
    with pytest.raises(ValueError, match="Special token ID in ordinary document 2"):
        evaluate(tokenizer, ["ab", "a"], batch_size=2, verify_roundtrip=False)


def test_changed_fingerprint_is_rejected_even_with_unchanged_vocabulary():
    class MutatingTokenizer(FixedTokenizer):
        def encode_batch(self, texts):
            self.version = "changed"
            return super().encode_batch(texts)

    with pytest.raises(ValueError, match="changed during evaluation"):
        evaluate(MutatingTokenizer())


@pytest.mark.parametrize("texts,message", [([], "empty text collection"), (["", ""], "no effective ordinary tokens")])
def test_empty_corpus_fails_explicitly(texts, message):
    with pytest.raises(ValueError, match=message):
        evaluate(texts=texts)


@pytest.mark.parametrize("overrides", [{"batch_size": 0}, {"batch_size": True}, {"context_lengths": [0]}, {"rare_thresholds": [-1]}])
def test_invalid_evaluation_parameters_fail(overrides):
    with pytest.raises(ValueError):
        evaluate(**overrides)


def test_model_cost_uses_actual_vocabulary_and_fixed_architecture():
    result = evaluation.estimate_model_cost(8192, 4)
    assert result["embedding_parameters"] == 3_145_728
    assert result["estimated_model_parameters"] == 17_538_816
    assert result["estimated_flops_per_byte"] == 6 * 17_538_816 / 4
    assert evaluation.estimate_model_cost(1024, None)["estimated_flops_per_byte"] is None
    assert evaluation.estimate_model_cost(4096, 4)["estimated_model_parameters"] == 14_393_088 + 4096 * 384


@pytest.mark.parametrize("vocab,bpt", [(0, 1), (True, 1), (2, 0), (2, -1), (2, float("nan")), (2, float("inf"))])
def test_invalid_model_cost_inputs_fail(vocab, bpt):
    with pytest.raises(ValueError):
        evaluation.estimate_model_cost(vocab, bpt)


def test_benchmark_times_encoding_only_after_one_warmup(monkeypatch):
    tokenizer = FixedTokenizer()
    clock_values = iter([10.0, 12.0, 20.0, 21.0, 30.0, 34.0])
    clock_encode_call_counts = []

    def perf_counter():
        clock_encode_call_counts.append(len(tokenizer.encode_calls))
        assert tokenizer.decode_calls == 0
        return next(clock_values)

    monkeypatch.setattr(evaluation.time, "perf_counter", perf_counter)
    result = evaluation.benchmark_encoding(tokenizer, ["ab", "a"], batch_size=1, repeats=3)
    assert clock_encode_call_counts == [2, 4, 4, 6, 6, 8]
    assert tokenizer.decode_calls == 0
    assert result["durations_seconds"] == [2, 1, 4]
    assert result["median_seconds"] == 2
    assert result["bytes_per_second"] == 1.5
    assert result["tokens_per_second"] == 1.5
    assert result["documents_per_second"] == 1
    assert result["total_tokens"] == 3
    assert result["warmup_passes"] == 1


@pytest.mark.parametrize("texts,batch_size,repeats", [([], 1, 1), ([""], 1, 1), (["a"], 0, 1), (["a"], 1, 0)])
def test_invalid_encoding_benchmark_inputs_fail(texts, batch_size, repeats):
    with pytest.raises(ValueError):
        evaluation.benchmark_encoding(FixedTokenizer(), texts, batch_size=batch_size, repeats=repeats)
