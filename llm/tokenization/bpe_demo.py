"""Small, fully traced BPE implementation for classroom examples only."""

from __future__ import annotations

from collections import Counter


def _merge_piece(piece: tuple[str, ...], pair: tuple[str, str]) -> tuple[tuple[str, ...], int]:
    merged: list[str] = []
    position = 0
    count = 0
    while position < len(piece):
        if position + 1 < len(piece) and piece[position:position + 2] == pair:
            merged.append(pair[0] + pair[1])
            position += 2
            count += 1
        else:
            merged.append(piece[position])
            position += 1
    return tuple(merged), count


def train_demo_bpe(
    pieces: dict[tuple[str, ...], int],
    initial_vocab: list[str],
    target_vocab_size: int,
    min_frequency: int = 1,
) -> dict:
    """Learn weighted adjacent-pair merges, breaking ties by existing token IDs.

    Pair frequency includes overlapping occurrences. Actual merges proceed
    left to right without overlap and are weighted by each piece's frequency.
    """
    if not initial_vocab or any(not isinstance(symbol, str) or len(symbol) != 1 for symbol in initial_vocab):
        raise ValueError("initial_vocab must contain individual base characters")
    if len(set(initial_vocab)) != len(initial_vocab):
        raise ValueError("initial_vocab must not contain duplicates")
    if isinstance(target_vocab_size, bool) or not isinstance(target_vocab_size, int) or target_vocab_size < len(initial_vocab):
        raise ValueError("target_vocab_size must be an integer at least the initial vocabulary size")
    if isinstance(min_frequency, bool) or not isinstance(min_frequency, int) or min_frequency < 1:
        raise ValueError("min_frequency must be a positive integer")
    vocab = {symbol: index for index, symbol in enumerate(initial_vocab)}
    current: Counter[tuple[str, ...]] = Counter()
    for piece, weight in pieces.items():
        if not isinstance(piece, tuple) or any(symbol not in vocab for symbol in piece):
            raise ValueError("each piece must be a tuple of known base characters")
        if isinstance(weight, bool) or not isinstance(weight, int) or weight <= 0:
            raise ValueError("piece weights must be positive integers")
        current[piece] += weight
    initial_symbol_count = sum(len(piece) * weight for piece, weight in current.items())
    merges: list[tuple[str, str]] = []
    history: list[dict] = []
    stop_reason = "target_vocab_size"
    while len(vocab) < target_vocab_size:
        frequencies: Counter[tuple[str, str]] = Counter()
        for piece, weight in current.items():
            for pair in zip(piece, piece[1:]):
                frequencies[pair] += weight
        if not frequencies:
            stop_reason = "no_pairs"
            break
        pair = min(frequencies, key=lambda candidate: (-frequencies[candidate], vocab[candidate[0]], vocab[candidate[1]]))
        if frequencies[pair] < min_frequency:
            stop_reason = "min_frequency"
            break
        pair_ids = (vocab[pair[0]], vocab[pair[1]])
        symbol = pair[0] + pair[1]
        if symbol not in vocab:
            vocab[symbol] = len(vocab)
        updated: Counter[tuple[str, ...]] = Counter()
        actual_merges = 0
        for piece, weight in current.items():
            merged_piece, merge_count = _merge_piece(piece, pair)
            updated[merged_piece] += weight
            actual_merges += merge_count * weight
        merges.append(pair)
        current = updated
        history.append({
            "rank": len(merges),
            "pair_frequencies": dict(sorted(frequencies.items(), key=lambda item: (vocab[item[0][0]], vocab[item[0][1]]))),
            "selected_pair": pair,
            "selected_pair_ids": pair_ids,
            "selection_rule": "maximum frequency, then lexicographically smallest token ID pair",
            "pair_frequency": frequencies[pair],
            "new_symbol": symbol,
            "new_id": vocab[symbol],
            "actual_merges": actual_merges,
            "pieces": dict(current),
            "vocab": dict(vocab),
            "symbol_count": sum(len(piece) * weight for piece, weight in current.items()),
        })
    return {
        "vocab": vocab, "merges": merges, "history": history,
        "initial_symbol_count": initial_symbol_count,
        "final_symbol_count": sum(len(piece) * weight for piece, weight in current.items()),
        "pieces": dict(current), "stop_reason": stop_reason,
    }


def encode_demo_piece(piece: str, vocab: dict[str, int], merges: list[tuple[str, str]]) -> list[int]:
    """Encode one piece by adjacent merge rank, rather than longest matching."""
    symbols = list(piece)
    unknown = [symbol for symbol in symbols if symbol not in vocab]
    if unknown:
        raise ValueError(f"unknown base character: {unknown[0]!r}")
    ranks = {pair: rank for rank, pair in reversed(list(enumerate(merges)))}
    while len(symbols) > 1:
        candidates = [(ranks[pair], position, pair) for position, pair in enumerate(zip(symbols, symbols[1:])) if pair in ranks]
        if not candidates:
            break
        _, _, pair = min(candidates)
        symbols = list(_merge_piece(tuple(symbols), pair)[0])
    try:
        return [vocab[symbol] for symbol in symbols]
    except KeyError as error:
        raise ValueError(f"merge creates symbol missing from vocabulary: {error.args[0]!r}") from error


def decode_demo(ids: list[int], vocab: dict[str, int]) -> str:
    """Reassemble the exact character strings represented by the token IDs."""
    inverse = {token_id: symbol for symbol, token_id in vocab.items()}
    try:
        return "".join(inverse[token_id] for token_id in ids)
    except KeyError as error:
        raise ValueError(f"unknown token ID: {error.args[0]!r}") from error
