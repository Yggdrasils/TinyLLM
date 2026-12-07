"""Verify saved figures and the mathematical data used by their plots."""

import pytest

from llm.data import visualization


@pytest.mark.parametrize("empty", [False, True])
def test_figures_are_nonempty_png_files(tmp_path, empty):
    lengths = [] if empty else [2, 4, 4, 8]
    frequencies = {} if empty else {"a": 0.25, " ": 0.2, "\n": 0.1, "\t": 0.05}
    visualization.plot_length_distribution(lengths, tmp_path / "plots" / "length.png")
    visualization.plot_length_cdf(lengths, tmp_path / "plots" / "cdf.png")
    visualization.plot_character_frequency(frequencies, tmp_path / "plots" / "characters.png")
    for name in ["length", "cdf", "characters"]:
        data = (tmp_path / "plots" / f"{name}.png").read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(data) > 1000


def test_empirical_cdf_includes_ties(monkeypatch, tmp_path):
    observed = {}

    def inspect(figure, output_path):
        line = figure.axes[0].lines[0]
        observed["x"] = list(line.get_xdata())
        observed["y"] = list(line.get_ydata())
        observed["drawstyle"] = line.get_drawstyle()
        figure.clear()

    monkeypatch.setattr(visualization, "_save_figure", inspect)
    visualization.plot_length_cdf([4, 2, 4, 8], tmp_path / "cdf.png")
    assert observed["x"] == [1, 2, 4, 8]
    assert observed["y"] == [0, 0.25, 0.75, 1]
    assert observed["drawstyle"] == "steps-post"


def test_character_plot_preserves_relative_frequencies_and_labels(monkeypatch, tmp_path):
    observed = {}

    def inspect(figure, output_path):
        axes = figure.axes[0]
        observed["heights"] = [bar.get_height() for bar in axes.patches]
        observed["labels"] = [tick.get_text() for tick in axes.get_xticklabels()]
        figure.clear()

    monkeypatch.setattr(visualization, "_save_figure", inspect)
    visualization.plot_character_frequency({"a": 0.25, " ": 0.2, "\n": 0.1, "\t": 0.05}, tmp_path / "characters.png")
    assert observed["heights"] == [0.25, 0.2, 0.1, 0.05]
    assert observed["labels"] == ["a", "<space>", r"\n", r"\t"]
