"""Exercise the full pipeline independently of the TinyStories corpus."""

import hashlib
import json
from pathlib import Path

import pytest

from llm.data.deduplication import compute_content_hash
from llm.data.prepare import prepare_documents, validate_config
from llm.data.records import RawDocument
from llm.data.sources import create_source
from llm.data.splitting import assign_split, should_sample
from llm.data.storage import compute_file_hash, read_documents
from scripts.prepare_data import main


def config_for(directory: Path) -> dict:
    return {
        "dataset": {"name": "Physics", "version": "v1", "source": "local", "revision": None},
        "splitting": {"dev_ratio": 0.5},
        "sampling": {"train_ratio": 1.0, "seed": 42},
        "statistics": {"top_k": 50, "count_characters": True,
                       "count_character_pairs": True, "plot_figures": False},
        "output": {"directory": str(directory)},
    }


def raw(texts, split="train"):
    return [RawDocument(f"physics:{split}:{i:08d}", text, split) for i, text in enumerate(texts, 1)]


def run(config, train, test, **kwargs):
    return prepare_documents(train, test, config, show_progress=False, **kwargs)


def texts(directory, split):
    return {doc.text for doc in read_documents(directory / f"{split}.jsonl")}


def test_pipeline_test_priority_conservation_and_persisted_integrity(tmp_path):
    directory = tmp_path / "out"
    config = config_for(directory)
    candidates = [f"Quantum physics document {i}." for i in range(100)]
    manifest = run(config, raw([" ", "shared", "shared", candidates[0], *candidates]),
                   raw(["shared", " shared\r\n", " ", "Test-only"], "validation"), require_nonempty=True)
    train = manifest["counts"]["train_source"]
    test = manifest["counts"]["test_source"]
    assert train["raw"] == 104
    assert train["empty"] == 1
    assert train["cross_split_duplicates"] == 2
    assert train["internal_duplicates"] == 1
    assert train["train"] + train["dev"] == 100
    assert test == {"raw": 4, "empty": 1, "internal_duplicates": 1, "test": 2}
    assert texts(directory, "test") == {"shared", "Test-only"}
    sets = [texts(directory, split) for split in ("train", "dev", "test")]
    assert all(sets[i].isdisjoint(sets[j]) for i in range(3) for j in range(i))
    statistics = json.loads((directory / "statistics.json").read_text(encoding="utf-8"))
    assert statistics["splits"]["train"]["document_count"] == train["train"]
    assert statistics["splits"]["dev"]["characters"] is None
    assert statistics["splits"]["test"] == {"document_count": 2}
    for name, metadata in manifest["output_files"].items():
        assert compute_file_hash(directory / name) == metadata["sha256"]
        assert (directory / name).stat().st_size == metadata["size_bytes"]
    assert manifest["validation"]["cross_split_duplicates_after_processing"] == 0
    assert json.loads((directory / "manifest.json").read_text(encoding="utf-8")) == manifest


def test_reproducible_across_output_directories_and_cwd(tmp_path, monkeypatch):
    candidates = raw([f"Entanglement {i}." for i in range(30)])
    first = run(config_for(tmp_path / "first"), candidates, raw(["Test"], "validation"))
    monkeypatch.chdir(tmp_path)
    second = run(config_for(tmp_path / "second"), candidates, raw(["Test"], "validation"))
    assert first["data_fingerprint"] == second["data_fingerprint"]
    for split in ("train", "dev", "test"):
        assert (tmp_path / "first" / f"{split}.jsonl").read_bytes() == (tmp_path / "second" / f"{split}.jsonl").read_bytes()


def test_sampling_never_changes_dev_or_test_and_counts_unsampled_duplicates(tmp_path):
    candidates = [f"Superposition {i}" for i in range(200)]
    full = config_for(tmp_path / "full")
    selected = config_for(tmp_path / "sampled")
    selected["sampling"]["train_ratio"] = 0.25
    dropped = next(text for text in candidates if assign_split(compute_content_hash(text), 0.5) == "train"
                   and not should_sample(compute_content_hash(text), 0.25, 42))
    documents = raw([*candidates, dropped])
    run(full, documents, raw(["Test"], "validation"))
    manifest = run(selected, documents, raw(["Test"], "validation"))
    for split in ("dev", "test"):
        assert texts(tmp_path / "full", split) == texts(tmp_path / "sampled", split)
    assert texts(tmp_path / "sampled", "train") < texts(tmp_path / "full", "train")
    counts = manifest["counts"]["train_source"]
    assert counts["internal_duplicates"] == 1
    assert counts["train_before_sampling"] == counts["train"] + counts["unsampled"]


def test_different_source_format_and_cli(tmp_path):
    import yaml

    train_path, test_path = tmp_path / "raw_train.txt", tmp_path / "raw_test.txt"
    train_path.write_text("===END===".join(f"Quantum mechanics {i}." for i in range(100)), encoding="utf-8")
    test_path.write_text("A qubit is a two-level system.===END===Entanglement is a resource.", encoding="utf-8")
    # Output is a sibling of the raw source directory, as required by safeguards.
    out = tmp_path.parent / f"{tmp_path.name}-out"
    config = config_for(out)
    config["source"] = {"format": "delimited_text", "separator": "===END===", "encoding": "utf-8",
                        "files": {"train": {"path": str(train_path), "source_split": "training"},
                                  "test": {"path": str(test_path), "source_split": "held-out"}}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    manifest = main(["--config", str(path)])
    assert manifest["validation"]["require_nonempty"] is True
    assert len(manifest["source_files"]) == 2
    assert manifest["source_files"][0]["sha256"] == hashlib.sha256(train_path.read_bytes()).hexdigest()
    assert manifest["counts"]["train_source"]["raw"] == 100
    assert all(doc.source_split == "held-out" for doc in read_documents(out / "test.jsonl"))


def test_nonempty_output_is_not_overwritten(tmp_path):
    marker = tmp_path / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run(config_for(tmp_path), [], [])
    assert marker.read_text(encoding="utf-8") == "keep"


def test_failed_iteration_cannot_publish_manifest(tmp_path):
    directory = tmp_path / "failed"

    def broken():
        yield RawDocument("one", "A record", "train")
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid")

    with pytest.raises(UnicodeDecodeError):
        run(config_for(directory), broken(), raw(["test"], "validation"))
    assert not (directory / "manifest.json").exists()


def test_formal_run_requires_all_splits(tmp_path):
    directory = tmp_path / "empty"
    with pytest.raises(RuntimeError, match="nonempty"):
        run(config_for(directory), [], [], require_nonempty=True)
    assert not (directory / "manifest.json").exists()


def test_empty_fixture_is_valid_json_and_has_null_statistics(tmp_path):
    run(config_for(tmp_path / "empty"), [], [])
    report = json.loads((tmp_path / "empty" / "statistics.json").read_text(encoding="utf-8"))
    assert report["splits"]["train"]["length"]["mean"] is None


@pytest.mark.parametrize(("section", "key", "value"), [
    ("splitting", "dev_ratio", 0), ("splitting", "dev_ratio", 1),
    ("splitting", "dev_ratio", float("nan")), ("sampling", "train_ratio", 0),
    ("sampling", "train_ratio", 1.01), ("sampling", "seed", True),
    ("statistics", "top_k", 0), ("statistics", "top_k", True),
    ("statistics", "count_characters", "false"),
])
def test_invalid_settings_fail_before_outputs(tmp_path, section, key, value):
    config = config_for(tmp_path / "out")
    config[section][key] = value
    with pytest.raises(ValueError):
        run(config, [], [])
    assert not (tmp_path / "out").exists()


def test_raw_directory_is_protected():
    config = config_for(Path("data/raw/accidental-output"))
    with pytest.raises(ValueError, match="data/raw"):
        validate_config(config, check_source_files=False)


def test_file_configuration_checks_sources_and_separator(tmp_path):
    config = config_for(tmp_path / "out")
    config["source"] = {"format": "delimited_text", "separator": "", "files": {}}
    with pytest.raises(ValueError, match="separator"):
        create_source(config, role="train")
    config["source"]["separator"] = "END"
    config["source"]["files"] = {"train": {"path": str(tmp_path / "missing"), "source_split": "train"}}
    with pytest.raises(FileNotFoundError):
        validate_config(config)


def test_iterable_pipeline_does_not_depend_on_adapter_format(tmp_path):
    config = config_for(tmp_path / "out")
    config["source"] = {"format": "in_memory_adapter", "parser_version": "v1"}
    manifest = run(config, raw(["Quantum theory"]), raw(["Test"], "validation"))
    assert manifest["fingerprint_rules"]["source"]["parser_version"] == "v1"


def test_malformed_source_metadata_fails_before_consuming_corpus(tmp_path):
    config = config_for(tmp_path / "out")
    config["source"] = {"format": "in_memory_adapter", "files": {"extra": 123}}
    with pytest.raises(ValueError, match="source.files.extra"):
        run(config, [], [])
    assert not (tmp_path / "out").exists()


def test_character_count_switch_skips_character_figure(tmp_path):
    config = config_for(tmp_path / "out")
    config["statistics"].update(count_characters=False, count_character_pairs=True, plot_figures=True)
    run(config, raw(["banana", "apple", "cat"]), [])
    figures = tmp_path / "out" / "figures"
    assert (figures / "document_length_distribution.png").is_file()
    assert (figures / "document_length_cdf.png").is_file()
    assert not (figures / "character_frequency.png").exists()
