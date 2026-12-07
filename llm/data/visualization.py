"""Save corpus summary figures without opening an interactive GUI."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


def _new_figure():
    # Import only when plotting is requested. FigureCanvasAgg avoids both a
    # graphical backend and pyplot's global registry of open figures.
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
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(output_path, format="png", dpi=160)
    finally:
        figure.clear()


def plot_length_distribution(lengths: Sequence[int], output_path: Path) -> None:
    """Plot counts of documents grouped by character length."""
    values = np.asarray(lengths, dtype=np.int64)
    figure, axes = _new_figure()
    if values.size:
        bins = min(80, max(1, int(np.sqrt(values.size))))
        axes.hist(values, bins=bins, color="#247b9e", edgecolor="white", linewidth=0.5)
    else:
        axes.text(0.5, 0.5, "No documents", ha="center", va="center", transform=axes.transAxes)
    axes.set(title="Document length distribution", xlabel="Document length (Unicode characters)", ylabel="Documents")
    _save_figure(figure, output_path)


def plot_length_cdf(lengths: Sequence[int], output_path: Path) -> None:
    """Plot the empirical P(length <= x), including repeated lengths."""
    values = np.asarray(lengths, dtype=np.int64)
    figure, axes = _new_figure()
    if values.size:
        unique, counts = np.unique(values, return_counts=True)
        probabilities = np.cumsum(counts) / values.size
        # A zero-probability point makes the first jump explicit; each unique
        # length has the cumulative probability including all its ties.
        x = np.concatenate(([unique[0] - 1], unique))
        y = np.concatenate(([0.0], probabilities))
        axes.step(x, y, where="post", color="#247b9e", linewidth=1.8)
    else:
        axes.text(0.5, 0.5, "No documents", ha="center", va="center", transform=axes.transAxes)
    axes.set(title="Document length cumulative distribution", xlabel="Document length (Unicode characters)", ylabel="Cumulative proportion", ylim=(0, 1.02))
    _save_figure(figure, output_path)


def _character_label(character: str) -> str:
    labels = {" ": "<space>", "\n": r"\n", "\t": r"\t", "\r": r"\r"}
    if character in labels:
        return labels[character]
    if not character.isprintable():
        return repr(character)[1:-1]
    return character


def plot_character_frequency(frequencies: Mapping[str, float], output_path: Path) -> None:
    """Plot supplied relative frequencies; the caller chooses the top K.

    Frequencies keep their denominator from the complete corpus, rather than
    being renormalized over only the displayed characters.
    """
    items = sorted(frequencies.items(), key=lambda item: (-item[1], item[0]))
    figure, axes = _new_figure()
    if items:
        axes.bar(range(len(items)), [frequency for _, frequency in items], color="#247b9e")
        axes.set_xticks(range(len(items)), [_character_label(char) for char, _ in items], rotation=60, ha="right")
    else:
        axes.text(0.5, 0.5, "No characters", ha="center", va="center", transform=axes.transAxes)
    axes.set(title="Most frequent characters", xlabel="Character", ylabel="Relative frequency")
    _save_figure(figure, output_path)
