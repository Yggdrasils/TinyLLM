"""Verify experiment isolation, artifact integrity and failures on tiny corpora."""

import csv
import hashlib
import json
from pathlib import Path

import pytest

from llm.data.records import Document
from llm.data.storage import compute_file_hash, write_document, write_json
from llm.tokenization.experiment import run_tokenizer_experiment, validate_experiment_config
from llm.tokenization.tokenizer import BPETokenizer, SPECIAL_TOKENS


@pytest.fixture
def experiment(tmp_path):
    data = tmp_path / "source"
    data.mkdir()
    counts = {}
    files = {}
    for split, texts in {
        "train": [f"Quantum qubits share coherent states. TRAINONLY {i}" for i in range(24)],
        "dev": [f"DEVONLY states {i}. \u91cf\u5b50" for i in range(4)],
    }.items():
        path = data / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as file:
            for index, text in enumerate(texts):
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                write_document(file, Document(f"{split}:{index}", text, split, split, digest))
        counts[split] = len(texts)
        files[path.name] = {"sha256": compute_file_hash(path), "size_bytes": path.stat().st_size}
    # Test intentionally does not exist and is not required.
    write_json(data / "manifest.json", {
        "schema_version": 1, "data_fingerprint": "a" * 64, "output_files": files,
        "validation": {"document_counts": counts, "count_conservation": True,
                       "content_hashes_verified": True, "cross_split_duplicates_after_processing": 0},
    })
    return {
        "data": {"directory": str(data), "train_ratio": 1.0, "seed": 42},
        "bpe": {"vocab_sizes": [280, 320], "min_frequency": 2,
                "special_tokens": SPECIAL_TOKENS.copy(), "training_batch_size": 5},
        "evaluation": {"batch_size": 3, "context_lengths": [16, 512], "rare_thresholds": [10, 100, 1000],
                       "verify_roundtrip": True, "speed_documents": 10, "speed_repeats": 1, "plot_figures": False},
        "output": {"directory": str(tmp_path / "out")},
    }


def test_full_experiment_reads_train_for_learning_never_opens_test(experiment, monkeypatch):
    seen = []
    original_train = BPETokenizer.train
    original_open = Path.open

    def spy_train(cls, texts, **kwargs):
        def observe():
            for batch in texts:
                seen.extend(batch)
                assert all("DEVONLY" not in text for text in batch)
                yield batch

        return original_train(observe(), **kwargs)

    def guarded_open(path, *args, **kwargs):
        assert path.name != "test.jsonl", "Phase 02 must never open Test"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(BPETokenizer, "train", classmethod(spy_train))
    monkeypatch.setattr(Path, "open", guarded_open)
    source = Path(experiment["data"]["directory"])
    input_hashes = {name: compute_file_hash(source / name) for name in ("train.jsonl", "dev.jsonl", "manifest.json")}
    result = run_tokenizer_experiment(experiment)
    assert len(seen) == 48
    assert result["training_sample"]["count"] == 24
    assert result["evaluation_corpus"]["count"] == 4
    assert result["validation"]["test_not_opened"] is True
    out = Path(experiment["output"]["directory"])
    rows = list(csv.DictReader((out / "comparison.csv").open(encoding="utf-8")))
    assert len(rows) == 2
    assert all(row["dev_roundtrip_accuracy"] == "1.0" for row in rows)
    assert all(row["estimated_compute_ratio_vs_8192"] == "" for row in rows)
    samples = []
    for target in (280, 320):
        directory = out / f"vocab_{target}"
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["tokenizer_fingerprint"] == compute_file_hash(directory / "tokenizer.json")
        samples.append(manifest["training_sample"])
        assert manifest["validation"]["dev_roundtrip_accuracy"] == 1
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        assert "token_counts" not in metrics["dev"]
        frequencies = list(csv.DictReader((directory / "token_frequencies_train.csv").open(encoding="utf-8")))
        assert len(frequencies) == manifest["actual_vocab_size"]
        assert {row["category"] for row in frequencies} == {"base_byte", "special", "merged"}
        assert all(int(row["count"]) == 0 for row in frequencies if row["category"] == "special")
        for name, metadata in manifest["output_files"].items():
            assert compute_file_hash(directory / name) == metadata["sha256"]
    assert samples[0] == samples[1]
    assert input_hashes == {name: compute_file_hash(source / name) for name in input_hashes}


def test_sample_rebuilt_for_each_candidate(experiment):
    experiment["data"]["train_ratio"] = 0.5
    result = run_tokenizer_experiment(experiment)
    assert 0 < result["training_sample"]["count"] < 24
    out = Path(experiment["output"]["directory"])
    first = json.loads((out / "vocab_280/manifest.json").read_text(encoding="utf-8"))
    second = json.loads((out / "vocab_320/manifest.json").read_text(encoding="utf-8"))
    assert first["training_sample"] == second["training_sample"]


def test_failed_second_candidate_keeps_completed_first_without_global_success(experiment, monkeypatch):
    original = BPETokenizer.train
    calls = 0

    def fail_second(cls, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("intentional failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(BPETokenizer, "train", classmethod(fail_second))
    with pytest.raises(RuntimeError, match="intentional"):
        run_tokenizer_experiment(experiment)
    out = Path(experiment["output"]["directory"])
    assert not (out / "manifest.json").exists()
    assert (out / "vocab_280/manifest.json").exists()
    assert not (out / "vocab_320/manifest.json").exists()


def test_modified_input_is_rejected_before_output(experiment):
    path = Path(experiment["data"]["directory"]) / "dev.jsonl"
    with path.open("a", encoding="utf-8") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="fingerprint"):
        run_tokenizer_experiment(experiment)
    assert not Path(experiment["output"]["directory"]).exists()


def test_output_cannot_overwrite_results(experiment):
    out = Path(experiment["output"]["directory"])
    out.mkdir()
    marker = out / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_tokenizer_experiment(experiment)
    assert marker.read_text(encoding="utf-8") == "keep"


def test_output_cannot_overlap_phase01(experiment):
    experiment["output"]["directory"] = str(Path(experiment["data"]["directory"]) / "tokenizer")
    with pytest.raises(ValueError, match="overlap"):
        run_tokenizer_experiment(experiment)


@pytest.mark.parametrize("section,key,value", [
    ("data", "train_ratio", 0), ("data", "train_ratio", float("nan")),
    ("data", "seed", True), ("bpe", "vocab_sizes", [260]),
    ("bpe", "vocab_sizes", [280, 280]), ("bpe", "vocab_sizes", [True]),
    ("bpe", "min_frequency", 0), ("bpe", "training_batch_size", 0),
    ("bpe", "special_tokens", list(reversed(SPECIAL_TOKENS))),
    ("evaluation", "batch_size", 0), ("evaluation", "context_lengths", []),
    ("evaluation", "rare_thresholds", [0]), ("evaluation", "verify_roundtrip", "false"),
    ("evaluation", "speed_repeats", 0),
])
def test_invalid_configuration(experiment, section, key, value):
    experiment[section][key] = value
    with pytest.raises(ValueError):
        validate_experiment_config(experiment)


def test_record_count_mismatch_has_no_success_marker(experiment):
    data = Path(experiment["data"]["directory"])
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    manifest["validation"]["document_counts"]["dev"] = 5
    write_json(data / "manifest.json", manifest)
    with pytest.raises(ValueError, match="expected 5"):
        run_tokenizer_experiment(experiment)
    assert not (Path(experiment["output"]["directory"]) / "vocab_280/manifest.json").exists()


@pytest.mark.parametrize("corruption", ["reserved_literal", "wrong_split"])
def test_record_errors_report_source_and_never_publish_candidate(experiment, corruption):
    data = Path(experiment["data"]["directory"])
    path = data / "train.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    if corruption == "reserved_literal":
        record["text"] = "Literal <eos> in body text"
        record["content_hash"] = hashlib.sha256(record["text"].encode("utf-8")).hexdigest()
    else:
        record["split"] = "dev"
    lines[0] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    manifest["output_files"]["train.jsonl"] = {"sha256": compute_file_hash(path), "size_bytes": path.stat().st_size}
    write_json(data / "manifest.json", manifest)
    with pytest.raises(ValueError, match="train:0"):
        run_tokenizer_experiment(experiment)
    out = Path(experiment["output"]["directory"])
    assert not (out / "manifest.json").exists()
    assert not (out / "vocab_280/manifest.json").exists()
