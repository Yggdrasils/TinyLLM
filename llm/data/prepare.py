"""Coordinate source-independent, reproducible text corpus preparation."""

from __future__ import annotations

from contextlib import ExitStack
from importlib.metadata import version
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
from typing import Iterable

from tqdm import tqdm

from llm.config import PROJECT_ROOT, resolve_path
from llm.data.cleaning import is_valid_text, normalize_text
from llm.data.deduplication import DeduplicationIndex, compute_content_hash
from llm.data.records import Document, RawDocument
from llm.data.splitting import assign_split, should_sample
from llm.data.statistics import CorpusStatistics
from llm.data.storage import compute_file_hash, read_documents, write_document, write_json


SPLITS = ("train", "dev", "test")
PROCESSING_RULES = {
    "normalization": "basic_v1",
    "hash_algorithm": "sha256",
    "deduplication": "exact",
    "test_priority": True,
    "duplicate_retention": "first_occurrence",
    "jsonl": "utf8_compact_lf_v1",
}


def _mapping(config: dict, key: str) -> dict:
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def _positive_integer(value: object, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def validate_config(config: dict, *, check_source_files: bool = True) -> None:
    """Validate phase settings before creating any output or consuming iterators.

    File checks belong to the CLI boundary. In-memory iterators do not need a
    source format or source files, but use exactly the same processing pipeline.
    """
    if not isinstance(config, dict):
        raise ValueError("configuration must be a mapping")
    dataset = _mapping(config, "dataset")
    for key in ("name", "version"):
        if not isinstance(dataset.get(key), str) or not dataset[key].strip():
            raise ValueError(f"dataset.{key} must be a nonempty string")
    for section, key, upper_inclusive in (
        ("splitting", "dev_ratio", False), ("sampling", "train_ratio", True)
    ):
        value = _mapping(config, section).get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0
                or (value > 1 if upper_inclusive else value >= 1)):
            operator = "<=" if upper_inclusive else "<"
            raise ValueError(f"{section}.{key} must satisfy 0 < ratio {operator} 1")
    if type(config["sampling"].get("seed")) is not int:
        raise ValueError("sampling.seed must be an integer")
    statistics = _mapping(config, "statistics")
    _positive_integer(statistics.get("top_k"), "statistics.top_k")
    for key in ("count_characters", "count_character_pairs", "plot_figures"):
        if type(statistics.get(key)) is not bool:
            raise ValueError(f"statistics.{key} must be a boolean")
    output = _mapping(config, "output").get("directory")
    if not isinstance(output, (str, Path)) or not str(output).strip():
        raise ValueError("output.directory must be a nonempty path")
    output_path = resolve_path(output)
    raw_root = resolve_path("data/raw")
    if output_path.is_relative_to(raw_root) or raw_root.is_relative_to(output_path):
        raise ValueError("output.directory must not overlap data/raw")
    source = config.get("source", {})
    if not isinstance(source, dict):
        raise ValueError("source must be a mapping")
    if check_source_files or source:
        files = source.get("files", {})
        if not isinstance(files, dict):
            raise ValueError("source.files must be a mapping")
        for role, entry in files.items():
            if not isinstance(entry, dict):
                raise ValueError(f"source.files.{role} must be a mapping")
            if "path" in entry and (not isinstance(entry["path"], (str, Path)) or not str(entry["path"]).strip()):
                raise ValueError(f"source.files.{role}.path must be a nonempty path")
            if "source_split" in entry and (not isinstance(entry["source_split"], str) or not entry["source_split"]):
                raise ValueError(f"source.files.{role}.source_split must be a nonempty string")
        if check_source_files:
            for role in ("train", "test"):
                entry = files.get(role)
                if not isinstance(entry, dict):
                    raise ValueError(f"source.files.{role} must be a mapping")
                if not isinstance(entry.get("source_split"), str) or not entry["source_split"]:
                    raise ValueError(f"source.files.{role}.source_split must be a nonempty string")
                if not isinstance(entry.get("path"), (str, Path)) or not str(entry["path"]).strip():
                    raise ValueError(f"source.files.{role}.path must be a nonempty path")
                path = resolve_path(entry["path"])
                if not path.is_file():
                    raise FileNotFoundError(f"Source file does not exist: {path}")
        for entry in files.values():
            if isinstance(entry, dict) and isinstance(entry.get("path"), (str, Path)):
                parent = resolve_path(entry["path"]).parent
                if output_path.is_relative_to(parent) or parent.is_relative_to(output_path):
                    raise ValueError("output.directory must not overlap a raw source directory")
    if output_path.exists() and (not output_path.is_dir() or any(output_path.iterdir())):
        raise FileExistsError(f"Output directory must be empty: {output_path}")


def _canonical_hash(value: dict) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _semantic_rules(config: dict) -> dict:
    source = config.get("source", {})
    return {
        "schema_version": 1,
        "dataset": config["dataset"],
        "processing": PROCESSING_RULES,
        "source": {key: value for key, value in source.items() if key != "files"},
        "source_splits": {
            role: entry.get("source_split")
            for role, entry in source.get("files", {}).items()
        },
        "splitting": {"method": "content_hash", **config["splitting"]},
        "sampling": {"method": "sha256_seed_content_hash", **config["sampling"]},
    }


def _program_version() -> dict:
    files = [PROJECT_ROOT / "llm/config.py", PROJECT_ROOT / "scripts/prepare_data.py"]
    files.extend(PROJECT_ROOT / "llm/data" / f"{name}.py" for name in (
        "records", "sources", "cleaning", "deduplication", "splitting",
        "statistics", "visualization", "storage", "prepare",
    ))
    hashes = {path.relative_to(PROJECT_ROOT).as_posix(): compute_file_hash(path) for path in files}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
            text=True, check=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {
        "git_commit": commit,
        "implementation_sha256": _canonical_hash(hashes),
        "source_file_hashes": hashes,
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "matplotlib", "PyYAML", "tqdm", "pytest")},
    }


def _validate_counts(counts: dict) -> None:
    train, test = counts["train_source"], counts["test_source"]
    if train["raw"] != sum(train[key] for key in (
        "empty", "cross_split_duplicates", "internal_duplicates", "unsampled", "train", "dev"
    )):
        raise RuntimeError("Train source document count conservation failed")
    if test["raw"] != test["empty"] + test["internal_duplicates"] + test["test"]:
        raise RuntimeError("Test source document count conservation failed")
    if train["train_before_sampling"] != train["unsampled"] + train["train"]:
        raise RuntimeError("Training sampling count conservation failed")


def _validate_outputs(directory: Path, expected: dict, *, require_nonempty: bool) -> dict:
    """Read persisted records back, checking hashes, isolation and actual counts."""
    seen: set[str] = set()
    actual = {}
    for split in SPLITS:
        count = 0
        for document in read_documents(directory / f"{split}.jsonl"):
            if document.split != split:
                raise RuntimeError(f"Incorrect split in {split}.jsonl")
            if not is_valid_text(document.text) or document.text != normalize_text(document.text):
                raise RuntimeError(f"Invalid normalized text in {split}.jsonl")
            if compute_content_hash(document.text) != document.content_hash:
                raise RuntimeError(f"Content hash mismatch in {split}.jsonl")
            if document.content_hash in seen:
                raise RuntimeError("Duplicate content within or across output splits")
            seen.add(document.content_hash)
            count += 1
        if count != expected[split]:
            raise RuntimeError(f"Output count mismatch in {split}.jsonl")
        if require_nonempty and count == 0:
            raise RuntimeError(f"Formal corpus must have a nonempty {split} split")
        actual[split] = count
    return {"document_counts": actual, "count_conservation": True,
            "content_hashes_verified": True, "cross_split_duplicates_after_processing": 0,
            "require_nonempty": require_nonempty}


def prepare_documents(
    train_documents: Iterable[RawDocument],
    test_documents: Iterable[RawDocument],
    config: dict,
    *,
    source_files: list[dict] | None = None,
    require_nonempty: bool = False,
    show_progress: bool = True,
) -> dict:
    """Prepare arbitrary raw document iterables; publish manifest only on success.

    ``source_files`` is optional provenance supplied by a file-based caller.
    Partial outputs remain inspectable after failure and must never be consumed
    without a success manifest. A new run requires a fresh, empty directory.
    """
    validate_config(config, check_source_files=False)
    directory = resolve_path(config["output"]["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    options = config["statistics"]
    test_index, train_index = DeduplicationIndex(), DeduplicationIndex()
    train_stats = CorpusStatistics(
        count_characters=options["count_characters"],
        count_character_pairs=options["count_character_pairs"],
    )
    dev_stats = CorpusStatistics(count_characters=False, count_character_pairs=False)
    test_counts = {"raw": 0, "empty": 0, "internal_duplicates": 0, "test": 0}
    train_counts = {key: 0 for key in (
        "raw", "empty", "cross_split_duplicates", "internal_duplicates",
        "train_before_sampling", "unsampled", "train", "dev",
    )}
    counts = {"train_source": train_counts, "test_source": test_counts}
    with ExitStack() as stack:
        files = {split: stack.enter_context((directory / f"{split}.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        )) for split in SPLITS}
        if show_progress:
            print("[1/5] Processing test documents")
        for raw in tqdm(test_documents, desc="Test", unit="doc", disable=not show_progress):
            test_counts["raw"] += 1
            text = normalize_text(raw.text)
            if not is_valid_text(text):
                test_counts["empty"] += 1
                continue
            content_hash = compute_content_hash(text)
            if test_index.contains(content_hash):
                test_counts["internal_duplicates"] += 1
                continue
            test_index.add(content_hash)
            write_document(files["test"], Document(raw.source_id, text, raw.source_split, "test", content_hash))
            test_counts["test"] += 1
        if show_progress:
            print("[2/5] Processing train documents")
        for raw in tqdm(train_documents, desc="Train candidates", unit="doc", disable=not show_progress):
            train_counts["raw"] += 1
            text = normalize_text(raw.text)
            if not is_valid_text(text):
                train_counts["empty"] += 1
                continue
            content_hash = compute_content_hash(text)
            if test_index.contains(content_hash):
                train_counts["cross_split_duplicates"] += 1
                continue
            if train_index.contains(content_hash):
                train_counts["internal_duplicates"] += 1
                continue
            train_index.add(content_hash)
            split = assign_split(content_hash, config["splitting"]["dev_ratio"])
            if split == "train":
                train_counts["train_before_sampling"] += 1
                if not should_sample(content_hash, config["sampling"]["train_ratio"], config["sampling"]["seed"]):
                    train_counts["unsampled"] += 1
                    continue
                train_stats.update(text)
            else:
                dev_stats.update(text)
            write_document(files[split], Document(raw.source_id, text, raw.source_split, split, content_hash))
            train_counts[split] += 1
    del train_index, test_index
    if show_progress:
        print("[3/5] Computing statistics")
    _validate_counts(counts)
    expected = {"train": train_counts["train"], "dev": train_counts["dev"], "test": test_counts["test"]}
    statistics = {
        "schema_version": 1, "counts": counts,
        "splits": {"train": train_stats.finalize(options["top_k"]),
                   "dev": dev_stats.finalize(options["top_k"]),
                   "test": {"document_count": test_counts["test"]}},
    }
    write_json(directory / "statistics.json", statistics)
    if show_progress:
        print("[4/5] Generating figures")
    if options["plot_figures"]:
        from llm.data.visualization import plot_character_frequency, plot_length_cdf, plot_length_distribution

        figure_dir = directory / "figures"
        figure_dir.mkdir()
        plot_length_distribution(train_stats.lengths, figure_dir / "document_length_distribution.png")
        plot_length_cdf(train_stats.lengths, figure_dir / "document_length_cdf.png")
        if options["count_characters"]:
            frequencies = {item["character"]: item["frequency"] for item in statistics["splits"]["train"]["characters"]["top"]}
            plot_character_frequency(frequencies, figure_dir / "character_frequency.png")
    if show_progress:
        print("[5/5] Validating dataset and saving manifest")
    validation = _validate_outputs(directory, expected, require_nonempty=require_nonempty)
    output_files = {
        path.relative_to(directory).as_posix(): {"size_bytes": path.stat().st_size, "sha256": compute_file_hash(path)}
        for path in sorted(directory.rglob("*")) if path.is_file()
    }
    semantic_rules = _semantic_rules(config)
    fingerprint = _canonical_hash({
        "rules": semantic_rules,
        "output_hashes": {split: output_files[f"{split}.jsonl"]["sha256"] for split in SPLITS},
    })
    manifest = {
        "schema_version": 1, "dataset": config["dataset"],
        "source_files": source_files or [],
        "processing": PROCESSING_RULES, "splitting": semantic_rules["splitting"],
        "sampling": semantic_rules["sampling"], "counts": counts,
        "config": json.loads(json.dumps(config, default=str, allow_nan=False)),
        "fingerprint_rules": semantic_rules,
        "output_files": output_files, "data_fingerprint": fingerprint,
        "validation": validation, "program": _program_version(),
        "provenance": {"source": config["dataset"].get("source"),
                       "license": config["dataset"].get("license"),
                       "license_status": "recorded_from_config" if config["dataset"].get("license") else "not_verified_locally"},
    }
    write_json(directory / "manifest.json", manifest)
    if show_progress:
        print("Data preparation completed.")
        for split in SPLITS:
            print(f"{split.title()} documents: {expected[split]:,}")
        print(f"Data fingerprint: {fingerprint}")
    return manifest
