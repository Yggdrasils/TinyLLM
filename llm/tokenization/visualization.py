"""Tokenizer evaluation figures from measured counts and document lengths."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np


def _new_figure():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(axis="y", alpha=0.2)
    axes.set_axisbelow(True)
    return figure, axes


def _save_figure(figure, output_path: Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(path, format="png", dpi=160)
    finally:
        figure.clear()


def _empty(axes, text: str) -> None:
    axes.text(0.5, 0.5, text, ha="center", va="center", transform=axes.transAxes)


def plot_candidate_metrics(train_metrics: dict, dev_metrics: dict, output_directory: Path) -> None:
    """Plot full Dev lengths including virtual EOS, and ordinary Train counts.

    ``token_counts`` may be a dense ID-indexed sequence or an ID/count mapping.
    Only positive counts enter the logarithmic rank plot; special IDs are
    excluded regardless of their observed frequency.
    """
    output_directory = Path(output_directory)
    lengths = np.asarray(dev_metrics["lengths_with_eos"], dtype=np.int64)
    figure, axes = _new_figure()
    if lengths.size:
        axes.hist(lengths, bins=min(80, max(1, int(np.sqrt(lengths.size)))), color="#287c9b", edgecolor="white", linewidth=0.5)
    else:
        _empty(axes, "No Dev documents")
    axes.set(title="Dev document token lengths (including one EOS)", xlabel="Tokens per document, including EOS", ylabel="Documents")
    _save_figure(figure, output_directory / "token_length_distribution.png")

    counts = train_metrics["token_counts"]
    entries = counts.items() if isinstance(counts, Mapping) else enumerate(counts)
    special_ids = set(train_metrics["special_token_ids"])
    ranked = sorted((int(count) for token_id, count in entries if int(token_id) not in special_ids and count > 0), reverse=True)
    figure, axes = _new_figure()
    if ranked:
        axes.loglog(np.arange(1, len(ranked) + 1), ranked, color="#b45f3c", linewidth=1.6)
    else:
        _empty(axes, "No observed ordinary Train tokens")
    axes.set(title="Train sample token frequency rank (special and zero-count IDs excluded)", xlabel="Ordinary token rank by frequency", ylabel="Body token count")
    _save_figure(figure, output_directory / "token_frequency_rank.png")


def _series(rows: list[dict], field: str) -> list[float]:
    return [float(row[field]) if row.get(field) is not None else float("nan") for row in rows]


def _finish_comparison(axes, rows: list[dict], title: str, ylabel: str) -> None:
    labels = [str(row["target_vocab_size"]) if row["actual_vocab_size"] == row["target_vocab_size"] else f"{row['target_vocab_size']}\n(actual {row['actual_vocab_size']})" for row in rows]
    axes.set_xticks(range(len(rows)), labels)
    axes.set(title=title, xlabel="Target vocabulary size (actual size shown when different)", ylabel=ylabel)
    if not rows:
        _empty(axes, "No completed candidates")
    handles, _ = axes.get_legend_handles_labels()
    if handles:
        axes.legend()


def plot_comparison(rows: list[dict], dev_lengths: dict[int, list[int]], output_directory: Path) -> None:
    """Save six comparison figures, using exact lengths for the Dev CDF.

    Rows contain measured candidate metrics. ``dev_lengths`` is keyed by the
    target vocabulary size, preserving separate candidates with equal actual
    vocabulary sizes. No Tokenizer or corpus files are read here.
    """
    rows = sorted(rows, key=lambda row: row["target_vocab_size"])
    output_directory = Path(output_directory)
    positions = list(range(len(rows)))

    figure, axes = _new_figure()
    for field, label, color in [("dev_bpt", "Bytes per body token", "#287c9b"), ("dev_cpt", "Characters per body token", "#b45f3c")]:
        axes.plot(positions, _series(rows, field), marker="o", label=label, color=color)
    _finish_comparison(axes, rows, "Dev encoding efficiency", "Bytes or characters per body token")
    _save_figure(figure, output_directory / "vocab_vs_encoding_efficiency.png")

    figure, axes = _new_figure()
    axes.plot(positions, _series(rows, "dev_entropy_bits"), marker="o", color="#287c9b")
    _finish_comparison(axes, rows, "Dev body token marginal entropy (special IDs excluded)", "Entropy (bits per body token)")
    _save_figure(figure, output_directory / "vocab_vs_token_entropy.png")

    figure, axes = _new_figure()
    thresholds = sorted({int(key.removeprefix("train_rare_lt_")) for row in rows for key in row if key.startswith("train_rare_lt_")})
    for threshold in thresholds:
        axes.plot(positions, _series(rows, f"train_rare_lt_{threshold}"), marker="o", label=f"Count < {threshold}")
    _finish_comparison(axes, rows, "Train sample rare ordinary token ratios (zero counts included)", "Fraction of ordinary vocabulary")
    axes.set_ylim(-0.02, 1.02)
    _save_figure(figure, output_directory / "vocab_vs_rare_ratio.png")

    figure, axes = _new_figure()
    axes.plot(positions, _series(rows, "estimated_flops_per_byte"), marker="o", color="#b45f3c")
    _finish_comparison(axes, rows, "Estimated model compute per Dev UTF-8 byte", "Estimated FLOPs per byte")
    _save_figure(figure, output_directory / "vocab_vs_estimated_compute.png")

    figure, axes = _new_figure()
    any_lengths = False
    for row in rows:
        target = row["target_vocab_size"]
        lengths = np.asarray(dev_lengths[target], dtype=np.int64)
        if not lengths.size:
            continue
        values, counts = np.unique(lengths, return_counts=True)
        x = np.concatenate(([values[0] - 1], values))
        y = np.concatenate(([0.0], np.cumsum(counts) / lengths.size))
        label = str(target) if target == row["actual_vocab_size"] else f"{target} (actual {row['actual_vocab_size']})"
        axes.step(x, y, where="post", label=label, linewidth=1.6)
        any_lengths = True
    if any_lengths:
        axes.legend(title="Target vocabulary")
    else:
        _empty(axes, "No Dev documents")
    axes.set(title="Dev empirical token length CDF (including one EOS)", xlabel="Tokens per document, including EOS", ylabel="Cumulative proportion", ylim=(0, 1.02))
    _save_figure(figure, output_directory / "dev_token_length_cdf.png")

    figure, axes = _new_figure()
    contexts = sorted({int(key.removeprefix("dev_coverage_")) for row in rows for key in row if key.startswith("dev_coverage_")})
    for context in contexts:
        axes.plot(positions, _series(rows, f"dev_coverage_{context}"), marker="o", label=f"Context {context}")
    _finish_comparison(axes, rows, "Dev context coverage (including one EOS)", "Fraction of documents fitting the context")
    axes.set_ylim(-0.02, 1.02)
    _save_figure(figure, output_directory / "vocab_vs_context_coverage.png")
