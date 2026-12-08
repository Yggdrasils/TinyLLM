import numpy as np
import pytest

from llm.tokenization import visualization


def _row(target, actual=None):
    return {
        "target_vocab_size": target, "actual_vocab_size": actual or target,
        "dev_bpt": 3.2, "dev_cpt": 3.0, "dev_entropy_bits": 4.0,
        "train_rare_lt_10": 0.1, "train_rare_lt_100": 0.2, "train_rare_lt_1000": 0.3,
        "estimated_flops_per_byte": 1234.0, "dev_coverage_128": 0.8,
        "dev_coverage_256": 0.9, "dev_coverage_512": 1.0,
    }


@pytest.mark.parametrize("targets", [[], [1024], [1024, 2048]])
def test_expected_png_outputs_with_fewer_than_two_candidates(tmp_path, targets):
    visualization.plot_candidate_metrics(
        {"token_counts": [10, 0, 3, 1], "special_token_ids": [0]},
        {"lengths_with_eos": [2, 3, 3, 9]}, tmp_path / "candidate",
    )
    visualization.plot_comparison([_row(target) for target in targets], {target: [2, 3, 3, 9] for target in targets}, tmp_path / "comparison")
    candidate_names = {"token_length_distribution.png", "token_frequency_rank.png"}
    comparison_names = {
        "vocab_vs_encoding_efficiency.png", "vocab_vs_token_entropy.png",
        "vocab_vs_rare_ratio.png", "vocab_vs_estimated_compute.png",
        "dev_token_length_cdf.png", "vocab_vs_context_coverage.png",
    }
    assert {path.name for path in (tmp_path / "candidate").iterdir()} == candidate_names
    assert {path.name for path in (tmp_path / "comparison").iterdir()} == comparison_names
    for path in tmp_path.rglob("*.png"):
        data = path.read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(data) > 1000


def test_frequency_rank_excludes_special_and_zero_counts(monkeypatch, tmp_path):
    observed = {}

    def inspect(figure, path):
        if path.name == "token_frequency_rank.png":
            axes = figure.axes[0]
            observed["x"] = list(axes.lines[0].get_xdata())
            observed["y"] = list(axes.lines[0].get_ydata())
            observed["scales"] = (axes.get_xscale(), axes.get_yscale())
        figure.clear()

    monkeypatch.setattr(visualization, "_save_figure", inspect)
    visualization.plot_candidate_metrics(
        {"token_counts": {0: 100, 1: 0, 2: 2, 3: 7}, "special_token_ids": [0]},
        {"lengths_with_eos": [2, 4]}, tmp_path,
    )
    assert observed == {"x": [1, 2], "y": [7, 2], "scales": ("log", "log")}


def test_cdf_uses_complete_lengths_and_retains_candidates_with_equal_actual_vocab(monkeypatch, tmp_path):
    observed = {}

    def inspect(figure, path):
        if path.name == "dev_token_length_cdf.png":
            observed["lines"] = [(list(line.get_xdata()), list(line.get_ydata()), line.get_label()) for line in figure.axes[0].lines]
        if path.name == "vocab_vs_encoding_efficiency.png":
            observed["labels"] = [tick.get_text() for tick in figure.axes[0].get_xticklabels()]
        figure.clear()

    monkeypatch.setattr(visualization, "_save_figure", inspect)
    visualization.plot_comparison([_row(2048, 300), _row(1024, 300)], {1024: [2, 3, 3, 9], 2048: [2, 2, 3, 9]}, tmp_path)
    assert observed["labels"] == ["1024\n(actual 300)", "2048\n(actual 300)"]
    assert len(observed["lines"]) == 2
    assert observed["lines"][0] == ([1, 2, 3, 9], [0, 0.25, 0.75, 1], "1024 (actual 300)")
    assert observed["lines"][1] == ([1, 2, 3, 9], [0, 0.5, 0.75, 1], "2048 (actual 300)")


def test_candidate_empty_inputs_and_null_comparison_metrics(tmp_path):
    visualization.plot_candidate_metrics({"token_counts": [], "special_token_ids": []}, {"lengths_with_eos": []}, tmp_path / "empty")
    row = _row(1024)
    row["dev_bpt"] = None
    visualization.plot_comparison([row], {1024: []}, tmp_path / "null")
