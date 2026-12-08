"""Streaming metrics and encode-only benchmarks for a frozen tokenizer."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import chain, islice
import math
from statistics import median
import time
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from llm.tokenization.tokenizer import BPETokenizer


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _snapshot(tokenizer: BPETokenizer) -> tuple[Any, ...]:
    fingerprint = getattr(tokenizer, "fingerprint", None)
    return (
        dict(tokenizer.get_vocab()),
        frozenset(tokenizer.special_token_ids),
        fingerprint() if callable(fingerprint) else None,
    )


def _length_statistics(lengths: Sequence[int]) -> dict[str, Any]:
    values = np.asarray(lengths, dtype=np.int64)
    percentiles = (25, 50, 75, 90, 95, 99)
    if not values.size:
        return {
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "percentiles": {f"p{p}": None for p in percentiles},
        }
    return {
        "min": int(values.min()),
        "max": int(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "percentiles": {
            f"p{p}": float(value)
            for p, value in zip(percentiles, np.percentile(values, percentiles))
        },
    }


def _category_statistics(counts: np.ndarray, token_ids: set[int]) -> dict[str, Any]:
    category_counts = counts[sorted(token_ids)]
    used = int(np.count_nonzero(category_counts))
    size = len(token_ids)
    return {
        "vocab_size": size,
        "used_count": used,
        "zero_frequency_count": size - used,
        "vocab_utilization": used / size if size else None,
    }


def evaluate_tokenizer(
    tokenizer: BPETokenizer,
    texts: Iterable[str],
    *,
    batch_size: int,
    context_lengths: list[int],
    rare_thresholds: list[int],
    verify_roundtrip: bool = True,
) -> dict[str, Any]:
    """Evaluate complete document text without inserting or counting control IDs.

    Frequency denominators cover the actual ordinary vocabulary, including
    unused entries. The hypothetical single EOS affects only the separate EOS
    lengths/totals and context coverage, never BPT or unigram entropy.

    Raw ``token_counts``, ``lengths`` and ``lengths_with_eos`` support plotting
    and frequency-table export; callers may remove them from summary reports.
    No complete token stream is retained beyond the current batch.
    """
    _positive_integer(batch_size, "batch_size")
    for value in context_lengths:
        _positive_integer(value, "context length")
    for value in rare_thresholds:
        _positive_integer(value, "rare threshold")
    if not isinstance(verify_roundtrip, bool):
        raise ValueError("verify_roundtrip must be a boolean")

    started = time.perf_counter()
    before = _snapshot(tokenizer)
    vocab = before[0]
    size = tokenizer.vocab_size
    if len(vocab) != size or set(vocab.values()) != set(range(size)):
        raise ValueError("Tokenizer IDs must cover the actual vocabulary range")
    special_ids = set(tokenizer.special_token_ids)
    all_ids = set(range(size))
    if not special_ids <= all_ids:
        raise ValueError("Special token ID is outside the actual vocabulary")
    ordinary_ids = all_ids - special_ids
    if not ordinary_ids:
        raise ValueError("Tokenizer has no ordinary vocabulary entries")

    counts = np.zeros(size, dtype=np.int64)
    lengths: list[int] = []
    total_characters = 0
    total_bytes = 0
    checked_roundtrips = 0
    iterator = iter(texts)
    while batch := list(islice(iterator, batch_size)):
        first_document = len(lengths) + 1
        for offset, text in enumerate(batch):
            if not isinstance(text, str):
                raise ValueError(f"Document {first_document + offset} must be text")
            total_characters += len(text)
            total_bytes += len(text.encode("utf-8"))
        encoded = tokenizer.encode_batch(batch)
        if len(encoded) != len(batch):
            raise ValueError(f"Encoder returned the wrong batch size at document {first_document}")
        flat = np.asarray(list(chain.from_iterable(encoded)))
        if flat.size:
            if flat.dtype.kind not in "iu" or flat.min() < 0 or flat.max() >= size:
                raise ValueError(f"Invalid token ID in batch beginning at document {first_document}")
            batch_counts = np.bincount(flat.astype(np.int64, copy=False), minlength=size)
            if any(batch_counts[token_id] for token_id in special_ids):
                offending = next(
                    offset for offset, ids in enumerate(encoded) if special_ids.intersection(ids)
                )
                raise ValueError(f"Special token ID in ordinary document {first_document + offending}")
            counts += batch_counts
        if verify_roundtrip:
            for offset, (text, ids) in enumerate(zip(batch, encoded)):
                decoded = tokenizer.decode(ids, skip_special_tokens=False)
                if decoded != text:
                    raise ValueError(f"Tokenizer roundtrip failed at document {first_document + offset}")
                checked_roundtrips += 1
        lengths.extend(len(ids) for ids in encoded)

    if _snapshot(tokenizer) != before:
        raise ValueError("Tokenizer changed during evaluation")
    document_count = len(lengths)
    if not document_count:
        raise ValueError("Cannot evaluate an empty text collection")
    total_tokens = int(counts.sum())
    if not total_tokens or not total_bytes:
        raise ValueError("Evaluation corpus has no effective ordinary tokens or UTF-8 bytes")

    ordinary_counts = counts[sorted(ordinary_ids)]
    positive_counts = ordinary_counts[ordinary_counts > 0]
    probabilities = positive_counts.astype(np.float64) / total_tokens
    entropy = float(-np.sum(probabilities * np.log2(probabilities)))
    used_count = int(positive_counts.size)
    ordinary_size = len(ordinary_ids)
    bytes_per_token = total_bytes / total_tokens
    lengths_with_eos = [length + 1 for length in lengths]
    eos_lengths_array = np.asarray(lengths_with_eos, dtype=np.int64)

    # The byte alphabet uses library-specific IDs, never raw byte values.
    category_statistics = {"base_byte": None, "merged": None}
    base_byte_ids = getattr(tokenizer, "base_byte_ids", None)
    if base_byte_ids is not None:
        base_byte_ids = set(base_byte_ids)
        if not base_byte_ids <= ordinary_ids:
            raise ValueError("Base byte IDs must belong to the ordinary vocabulary")
        category_statistics = {
            "base_byte": _category_statistics(counts, base_byte_ids),
            "merged": _category_statistics(counts, ordinary_ids - base_byte_ids),
        }

    return {
        "document_count": document_count,
        "actual_vocab_size": size,
        "ordinary_vocab_size": ordinary_size,
        "special_token_ids": sorted(special_ids),
        "total_characters": total_characters,
        "total_utf8_bytes": total_bytes,
        "total_tokens": total_tokens,
        "total_tokens_with_eos": total_tokens + document_count,
        "bytes_per_token": bytes_per_token,
        "characters_per_token": total_characters / total_tokens,
        "byte_sequence_reduction": 1 - total_tokens / total_bytes,
        "entropy_bits": entropy,
        "effective_vocab_size": 2**entropy,
        "unigram_nll_nats": entropy * math.log(2),
        "unigram_bits_per_byte": entropy / bytes_per_token,
        "normalized_entropy": entropy / math.log2(ordinary_size) if ordinary_size > 1 else None,
        "vocab_utilization": used_count / ordinary_size,
        "zero_frequency_count": ordinary_size - used_count,
        "rare_ratios": {
            f"rare_lt_{threshold}": int(np.count_nonzero(ordinary_counts < threshold)) / ordinary_size
            for threshold in rare_thresholds
        },
        "category_statistics": category_statistics,
        "length": _length_statistics(lengths),
        "length_with_eos": _length_statistics(lengths_with_eos),
        "context_coverage": {
            str(context): {
                "coverage": int(np.count_nonzero(eos_lengths_array <= context)) / document_count,
                "exceeding_documents": int(np.count_nonzero(eos_lengths_array > context)),
            }
            for context in context_lengths
        },
        "roundtrip_accuracy": checked_roundtrips / document_count if verify_roundtrip else None,
        "roundtrip_documents": checked_roundtrips,
        "evaluation_seconds": time.perf_counter() - started,
        "token_counts": counts.tolist(),
        "lengths": lengths,
        "lengths_with_eos": lengths_with_eos,
    }


def estimate_model_cost(vocab_size: int, bytes_per_token: float | None) -> dict[str, Any]:
    """Estimate the fixed 8-layer, width-384, tied-embedding architecture.

    FLOPs/byte is the coarse dense-model estimate ``6N / BPT`` rather than a
    measured training cost or a model-quality metric.
    """
    _positive_integer(vocab_size, "vocab_size")
    if bytes_per_token is not None and (
        isinstance(bytes_per_token, bool)
        or not isinstance(bytes_per_token, (int, float))
        or not math.isfinite(bytes_per_token)
        or bytes_per_token <= 0
    ):
        raise ValueError("bytes_per_token must be positive and finite, or None")
    width, layers, positions = 384, 8, 512
    embedding_parameters = vocab_size * width
    parameters = embedding_parameters + positions * width + layers * (12 * width**2 + 13 * width) + 2 * width
    return {
        "embedding_parameters": embedding_parameters,
        "estimated_model_parameters": parameters,
        "estimated_flops_per_byte": 6 * parameters / bytes_per_token if bytes_per_token is not None else None,
    }


def benchmark_encoding(
    tokenizer: BPETokenizer,
    texts: list[str],
    *,
    batch_size: int,
    repeats: int,
) -> dict[str, Any]:
    """Warm up once, then time only repeated batched encoding of loaded text.

    Batch construction, byte/token counting, decoding, and tokenizer snapshots
    are outside the measured intervals. The complete warm-up pass supplies
    token counts without adding statistics work to the measured encoding loop.
    """
    _positive_integer(batch_size, "batch_size")
    _positive_integer(repeats, "repeats")
    if not texts:
        raise ValueError("Encoding benchmark requires at least one document")
    if any(not isinstance(text, str) for text in texts):
        raise ValueError("Encoding benchmark documents must be text")
    total_bytes = sum(len(text.encode("utf-8")) for text in texts)
    if not total_bytes:
        raise ValueError("Encoding benchmark requires nonempty UTF-8 text")
    batches = [texts[index : index + batch_size] for index in range(0, len(texts), batch_size)]
    before = _snapshot(tokenizer)
    total_tokens = 0
    for batch in batches:
        encoded = tokenizer.encode_batch(batch)
        if len(encoded) != len(batch):
            raise ValueError("Encoder returned the wrong benchmark batch size")
        total_tokens += sum(len(ids) for ids in encoded)
    if not total_tokens:
        raise ValueError("Encoding benchmark produced no ordinary tokens")

    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        for batch in batches:
            tokenizer.encode_batch(batch)
        durations.append(time.perf_counter() - started)
    if _snapshot(tokenizer) != before:
        raise ValueError("Tokenizer changed during encoding benchmark")
    median_seconds = median(durations)
    if median_seconds <= 0:
        raise ValueError("Encoding benchmark duration must be positive")
    return {
        "document_count": len(texts),
        "total_utf8_bytes": total_bytes,
        "total_tokens": total_tokens,
        "batch_size": batch_size,
        "repeats": repeats,
        "warmup_passes": 1,
        "durations_seconds": durations,
        "median_seconds": median_seconds,
        "bytes_per_second": total_bytes / median_seconds,
        "tokens_per_second": total_tokens / median_seconds,
        "documents_per_second": len(texts) / median_seconds,
    }
