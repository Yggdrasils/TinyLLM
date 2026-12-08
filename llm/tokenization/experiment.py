"""Adapt standardized documents to sequential, auditable BPE experiments."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from itertools import islice
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import time
from typing import Iterable, Iterator

import yaml

from llm.config import PROJECT_ROOT, resolve_path
from llm.data.splitting import should_sample
from llm.data.storage import compute_file_hash, read_documents, write_json
from llm.tokenization.evaluation import benchmark_encoding, estimate_model_cost, evaluate_tokenizer
from llm.tokenization.tokenizer import BPETokenizer, SPECIAL_TOKENS


EXAMPLES = [
    "Once upon a time, there was a little cat.", "0123456789, 42.5!",
    "  leading and trailing  ", "a\n\nb\t", "\u91cf\u5b50\u8ba1\u7b97",
    "\u00e9", "e\u0301", "\U0001f600", "", " \t\n",
]
STANDARD_SIZES = {1024, 2048, 4096, 8192, 16384}


def _positive_int(value: object, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _positive_list(value: object, name: str) -> None:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a nonempty list")
    for item in value:
        _positive_int(item, name)
    if len(set(value)) != len(value):
        raise ValueError(f"{name} must contain distinct values")


def validate_experiment_config(config: dict) -> tuple[Path, Path]:
    """Validate all configuration and output protection before reading corpus."""
    if not isinstance(config, dict):
        raise ValueError("config must be a mapping")
    for key in ("data", "bpe", "evaluation", "output"):
        if not isinstance(config.get(key), dict):
            raise ValueError(f"{key} must be a mapping")
    data, bpe, evaluation = (config[key] for key in ("data", "bpe", "evaluation"))
    ratio = data.get("train_ratio")
    if (type(ratio) not in (int, float) or not math.isfinite(ratio) or not 0 < ratio <= 1):
        raise ValueError("data.train_ratio must be in (0, 1]")
    if type(data.get("seed")) is not int:
        raise ValueError("data.seed must be an integer")
    _positive_list(bpe.get("vocab_sizes"), "bpe.vocab_sizes")
    if min(bpe["vocab_sizes"]) < 261:
        raise ValueError("vocab sizes must include 256 base bytes and five specials (>=261)")
    if bpe.get("special_tokens") != SPECIAL_TOKENS:
        raise ValueError("bpe.special_tokens must use the five fixed tokens in order")
    for key in ("min_frequency", "training_batch_size"):
        _positive_int(bpe.get(key), f"bpe.{key}")
    for key in ("batch_size", "speed_documents", "speed_repeats"):
        _positive_int(evaluation.get(key), f"evaluation.{key}")
    for key in ("context_lengths", "rare_thresholds"):
        _positive_list(evaluation.get(key), f"evaluation.{key}")
    for key in ("verify_roundtrip", "plot_figures"):
        if type(evaluation.get(key)) is not bool:
            raise ValueError(f"evaluation.{key} must be a boolean")
    for section in ("data", "output"):
        value = config[section].get("directory")
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError(f"{section}.directory must be a nonempty path")
    data_path = resolve_path(data["directory"])
    output = resolve_path(config["output"]["directory"])
    for protected in (data_path, resolve_path("data")):
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("output directory must not overlap input data")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Output directory must be empty: {output}")
    return data_path, output


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def validate_data_manifest(directory: Path) -> dict:
    """Verify Phase 01 Train/Dev only; Test is never opened by this phase."""
    path = directory / "manifest.json"
    with path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Expected a Phase 01 schema_version 1 manifest")
    if not _is_digest(manifest.get("data_fingerprint")):
        raise ValueError("Invalid Phase 01 data_fingerprint")
    validation = manifest.get("validation")
    if (not isinstance(validation, dict) or validation.get("count_conservation") is not True
            or validation.get("content_hashes_verified") is not True
            or validation.get("cross_split_duplicates_after_processing") != 0):
        raise ValueError("Phase 01 integrity validation is missing or failed")
    counts = validation.get("document_counts", {})
    outputs = manifest.get("output_files", {})
    if not isinstance(counts, dict) or not isinstance(outputs, dict):
        raise ValueError("Phase 01 document_counts/output_files must be mappings")
    for split in ("train", "dev"):
        _positive_int(counts.get(split), f"Phase 01 {split} document count")
        name = f"{split}.jsonl"
        metadata = outputs.get(name)
        if not isinstance(metadata, dict) or not _is_digest(metadata.get("sha256")):
            raise ValueError(f"Missing source metadata: {name}")
        if type(metadata.get("size_bytes")) is not int or metadata["size_bytes"] < 0:
            raise ValueError(f"Invalid size metadata: {name}")
        source = directory / name
        if source.stat().st_size != metadata["size_bytes"] or compute_file_hash(source) != metadata["sha256"]:
            raise ValueError(f"Phase 01 file fingerprint mismatch: {source}")
    return manifest


def _text_iterator(
    path: Path, *, split: str, expected_count: int, ratio: float, seed: int, report: dict
) -> Iterator[str]:
    """Rebuild one ordered sample and verify the entire persisted split."""
    digest = hashlib.sha256()
    read_count = selected = characters = byte_count = 0
    for document in read_documents(path):
        read_count += 1
        if document.split != split:
            raise ValueError(f"{document.source_id}: expected {split}, found {document.split}")
        if hashlib.sha256(document.text.encode("utf-8")).hexdigest() != document.content_hash:
            raise ValueError(f"{document.source_id}: document content hash mismatch")
        for special in SPECIAL_TOKENS:
            if special in document.text:
                raise ValueError(f"{document.source_id}: reserved token literal {special!r} in body text")
        if split == "train" and not should_sample(document.content_hash, ratio, seed):
            continue
        selected += 1
        characters += len(document.text)
        byte_count += len(document.text.encode("utf-8"))
        digest.update((document.content_hash + "\n").encode("ascii"))
        yield document.text
    if read_count != expected_count:
        raise ValueError(f"{split}: expected {expected_count} records, read {read_count}")
    if not selected or not byte_count:
        raise ValueError(f"{split}: empty sample or no effective text")
    report.update(read_count=read_count, count=selected, total_characters=characters,
                  total_utf8_bytes=byte_count, fingerprint=digest.hexdigest())


def _batches(texts: Iterable[str], batch_size: int) -> Iterator[list[str]]:
    iterator = iter(texts)
    while batch := list(islice(iterator, batch_size)):
        yield batch


def _environment() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                                text=True, check=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    files = sorted((PROJECT_ROOT / "llm/tokenization").glob("*.py"))
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu": platform.processor(), "logical_cpu_count": os.cpu_count(), "git_commit": commit,
        "dependencies": {name: version(name) for name in ("tokenizers", "numpy", "matplotlib", "PyYAML")},
        "threads": {key: os.environ.get(key) for key in (
            "RAYON_NUM_THREADS", "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS"
        )},
        "program_files": {path.relative_to(PROJECT_ROOT).as_posix(): compute_file_hash(path) for path in files},
    }


def _peak_working_set() -> int | None:
    """Get the OS-reported process high-water mark without a monitoring library."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage"
                )
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError()
        return int(counters.PeakWorkingSetSize)
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == "Darwin" else 1024))


def _output_files(directory: Path) -> dict:
    return {path.relative_to(directory).as_posix(): {
        "size_bytes": path.stat().st_size, "sha256": compute_file_hash(path)
    } for path in sorted(directory.rglob("*")) if path.is_file() and path != directory / "manifest.json"}


def _write_frequency_csv(path: Path, tokenizer: BPETokenizer, metrics: dict) -> None:
    special_ids, base_ids = tokenizer.special_token_ids, tokenizer.base_byte_ids
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["token_id", "token", "category", "count", "probability"])
        for token_id, count in enumerate(metrics["token_counts"]):
            category = "special" if token_id in special_ids else (
                "base_byte" if token_id in base_ids else "merged"
            )
            writer.writerow([token_id, tokenizer.id_to_token(token_id), category, count, count / metrics["total_tokens"]])


def _compact_metrics(metrics: dict) -> dict:
    return {key: value for key, value in metrics.items()
            if key not in ("token_counts", "lengths", "lengths_with_eos", "special_token_ids")}


def _comparison_row(target: int, tokenizer: BPETokenizer, metrics: dict, train_sample: dict) -> dict:
    train, dev, cost, speed = (metrics[key] for key in ("train_sample", "dev", "estimated_model_cost", "encoding_speed"))
    row = {
        "target_vocab_size": target, "actual_vocab_size": tokenizer.vocab_size,
        "merge_count": tokenizer.model_details()["merge_count"],
        "train_sample_documents": train_sample["count"], "train_sample_bytes": train["total_utf8_bytes"],
        "train_sample_tokens": train["total_tokens"], "dev_documents": dev["document_count"],
        "dev_bytes": dev["total_utf8_bytes"], "dev_tokens": dev["total_tokens"],
        "dev_bpt": dev["bytes_per_token"], "dev_cpt": dev["characters_per_token"],
        "dev_entropy_bits": dev["entropy_bits"], "dev_effective_vocab_size": dev["effective_vocab_size"],
        "dev_unigram_bits_per_byte": dev["unigram_bits_per_byte"],
        "train_vocab_utilization": train["vocab_utilization"],
        "dev_roundtrip_accuracy": dev["roundtrip_accuracy"],
        "train_seconds": metrics["train_seconds"],
        "encode_bytes_per_second": speed["bytes_per_second"],
        "encode_tokens_per_second": speed["tokens_per_second"],
        **cost,
    }
    for threshold in sorted({10, 100, 1000} | {int(key.removeprefix("rare_lt_")) for key in train["rare_ratios"]}):
        row[f"train_rare_lt_{threshold}"] = train["rare_ratios"].get(f"rare_lt_{threshold}")
    for percentile in (50, 95, 99):
        row[f"dev_p{percentile}_with_eos"] = dev["length_with_eos"]["percentiles"][f"p{percentile}"]
    for threshold in sorted({128, 256, 512, 1024} | {int(key) for key in dev["context_coverage"]}):
        row[f"dev_coverage_{threshold}"] = dev["context_coverage"].get(str(threshold), {}).get("coverage")
    return row


def run_tokenizer_experiment(config: dict) -> dict:
    """Train each candidate on the same ordered sample, then freeze and evaluate."""
    data_path, output = validate_experiment_config(config)
    print("[Tokenizer] Verifying Phase 01 Train/Dev fingerprints (Test is isolated)", flush=True)
    source = validate_data_manifest(data_path)
    phase_manifest_hash = compute_file_hash(data_path / "manifest.json")
    output.mkdir(parents=True, exist_ok=True)
    serializable_config = json.loads(json.dumps(config, default=str, allow_nan=False))
    with (output / "config_snapshot.yaml").open("w", encoding="utf-8", newline="\n") as file:
        yaml.safe_dump(serializable_config, file, sort_keys=False, allow_unicode=True)
    environment = _environment()
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    evaluation = config["evaluation"]
    expected = source["validation"]["document_counts"]
    rows, candidates, dev_lengths = [], [], {}
    reference_sample = reference_dev = None

    def text_factory(split: str, report: dict) -> Iterator[str]:
        return _text_iterator(data_path / f"{split}.jsonl", split=split, expected_count=expected[split],
                              ratio=config["data"]["train_ratio"], seed=config["data"]["seed"], report=report)

    speed_texts: list[str] = []
    # Read only the first configured Dev records for the warmed encoding benchmark.
    dev_reader = read_documents(data_path / "dev.jsonl")
    try:
        for doc in islice(dev_reader, evaluation["speed_documents"]):
            if doc.split != "dev":
                raise ValueError(f"{doc.source_id}: expected dev split")
            speed_texts.append(doc.text)
    finally:
        dev_reader.close()

    for target in config["bpe"]["vocab_sizes"]:
        print(f"[Tokenizer] Training target V={target}", flush=True)
        directory = output / f"vocab_{target}"
        directory.mkdir()
        sample: dict = {}
        train_started = time.perf_counter()
        tokenizer = BPETokenizer.train(
            _batches(text_factory("train", sample), config["bpe"]["training_batch_size"]),
            vocab_size=target, min_frequency=config["bpe"]["min_frequency"],
            special_tokens=config["bpe"]["special_tokens"], show_progress=True,
        )
        train_seconds = time.perf_counter() - train_started
        sample.update(ratio=config["data"]["train_ratio"], seed=config["data"]["seed"])
        if reference_sample is not None and sample != reference_sample:
            raise RuntimeError("Training sample differs between candidates")
        reference_sample = sample
        before_save = tokenizer.encode_batch(EXAMPLES)
        tokenizer.save(directory / "tokenizer.json")
        tokenizer = BPETokenizer.load(directory / "tokenizer.json")
        if before_save != tokenizer.encode_batch(EXAMPLES):
            raise RuntimeError("Saving/loading changed token IDs")
        fingerprint = compute_file_hash(directory / "tokenizer.json")
        frozen_state = tokenizer.fingerprint()
        print(f"[Tokenizer] Actual V={tokenizer.vocab_size}; evaluating Train sample and Dev", flush=True)
        reports, raw_metrics = {}, {}
        for split, label in (("train", "train_sample"), ("dev", "dev")):
            report: dict = {}
            raw_metrics[label] = evaluate_tokenizer(
                tokenizer, text_factory(split, report), batch_size=evaluation["batch_size"],
                context_lengths=evaluation["context_lengths"], rare_thresholds=evaluation["rare_thresholds"],
                verify_roundtrip=evaluation["verify_roundtrip"],
            )
            reports[label] = report
            print(f"[Tokenizer] {label}: {report['count']:,} docs; BPT={raw_metrics[label]['bytes_per_token']:.4f}", flush=True)
        if reports["train_sample"] != {key: value for key, value in sample.items() if key not in ("ratio", "seed")}:
            raise RuntimeError("Train evaluation sample differs from training sample")
        if reference_dev is not None and reports["dev"] != reference_dev:
            raise RuntimeError("Dev evaluation corpus differs between candidates")
        reference_dev = reports["dev"]
        speed = benchmark_encoding(tokenizer, speed_texts, batch_size=evaluation["batch_size"], repeats=evaluation["speed_repeats"])
        if tokenizer.fingerprint() != frozen_state or compute_file_hash(directory / "tokenizer.json") != fingerprint:
            raise RuntimeError("Frozen tokenizer changed during evaluation")
        metrics = {label: _compact_metrics(value) for label, value in raw_metrics.items()}
        metrics.update(train_seconds=train_seconds, encoding_speed=speed,
                       estimated_model_cost=estimate_model_cost(tokenizer.vocab_size, metrics["dev"]["bytes_per_token"]))
        write_json(directory / "metrics.json", metrics)
        for label, file_label in (("train_sample", "train"), ("dev", "dev")):
            _write_frequency_csv(directory / f"token_frequencies_{file_label}.csv", tokenizer, raw_metrics[label])
        examples = []
        for text in EXAMPLES:
            ids = tokenizer.encode(text)
            decoded = tokenizer.decode(ids)
            if decoded != text:
                raise RuntimeError("Fixed example roundtrip failed")
            examples.append({"text": text, "pre_tokens": tokenizer.pre_tokenize(text), "ids": ids,
                             "tokens": [tokenizer.id_to_token(item) for item in ids], "decoded": decoded, "roundtrip": True})
        write_json(directory / "examples.json", {"examples": examples})
        if evaluation["plot_figures"]:
            from llm.tokenization.visualization import plot_candidate_metrics

            plot_candidate_metrics(raw_metrics["train_sample"], raw_metrics["dev"], directory / "figures")
        dev_lengths[target] = raw_metrics["dev"]["lengths_with_eos"]
        row = _comparison_row(target, tokenizer, metrics, sample)
        rows.append(row)
        details = tokenizer.model_details()
        candidate = {
            "schema_version": 1, "algorithm": "byte_level_bpe", "target_vocab_size": target, **details,
            "target_reached": tokenizer.vocab_size == target,
            "stopping_fact": "target_reached" if tokenizer.vocab_size == target else "trainer_stopped_before_target",
            "data_fingerprint": source["data_fingerprint"],
            "train_file_sha256": source["output_files"]["train.jsonl"]["sha256"],
            "dev_file_sha256": source["output_files"]["dev.jsonl"]["sha256"],
            "training_sample": sample, "evaluation_corpus": reports["dev"],
            "tokenizer_fingerprint": fingerprint,
            "special_tokens": json.loads((directory / "special_tokens.json").read_text(encoding="utf-8")),
            "config": serializable_config, "versions": environment,
            "timing": {"train_seconds": train_seconds},
            "resources": {"process_peak_working_set_bytes": _peak_working_set(), "scope": "process_lifetime_high_water_mark"},
            "output_files": _output_files(directory),
            "validation": {"saved_reload_ids_equal": True, "frozen_after_evaluation": True, "test_not_opened": True,
                           "roundtrip_verified": evaluation["verify_roundtrip"],
                           "train_roundtrip_accuracy": metrics["train_sample"]["roundtrip_accuracy"],
                           "dev_roundtrip_accuracy": metrics["dev"]["roundtrip_accuracy"]},
        }
        write_json(directory / "manifest.json", candidate)
        candidates.append({"target_vocab_size": target, "manifest": f"vocab_{target}/manifest.json",
                           "tokenizer_fingerprint": fingerprint})
        del tokenizer, raw_metrics

    baseline = next((row for row in rows if row["target_vocab_size"] == 8192), None) if set(config["bpe"]["vocab_sizes"]) == STANDARD_SIZES else None
    for row in rows:
        row["dev_token_difference_vs_8192"] = row["dev_tokens"] / baseline["dev_tokens"] - 1 if baseline else None
        row["estimated_compute_ratio_vs_8192"] = row["estimated_flops_per_byte"] / baseline["estimated_flops_per_byte"] if baseline else None
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    recommendation = min(rows, key=lambda row: row["estimated_flops_per_byte"])
    write_json(output / "comparison.json", {
        "rows": [{**row, "metrics_path": f"vocab_{row['target_vocab_size']}/metrics.json"} for row in rows],
        "recommendation": {"lowest_estimated_compute_target": recommendation["target_vocab_size"],
                           "final_selection": None,
                           "basis": "Dev BPT and fixed-body dense-model estimate; assess coverage and rarity alongside cost.",
                           "limitations": "Subset training; unigram entropy and cost are not model quality, Loss, PPL or BPB. Full retraining is a separate user choice."},
    })
    if evaluation["plot_figures"]:
        from llm.tokenization.visualization import plot_comparison

        plot_comparison(rows, dev_lengths, output / "figures")
    # Recheck only the inputs used by this phase, without reading Test.
    for split in ("train", "dev"):
        if compute_file_hash(data_path / f"{split}.jsonl") != source["output_files"][f"{split}.jsonl"]["sha256"]:
            raise RuntimeError(f"{split} input changed during experiment")
    if compute_file_hash(data_path / "manifest.json") != phase_manifest_hash:
        raise RuntimeError("Phase 01 manifest changed during experiment")
    if len(rows) != len(config["bpe"]["vocab_sizes"]):
        raise RuntimeError("Comparison row count mismatch")
    for entry in candidates:
        candidate_path = output / entry["manifest"]
        candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
        if candidate["training_sample"] != reference_sample or candidate["evaluation_corpus"] != reference_dev:
            raise RuntimeError("Persisted candidate corpus mismatch")
        candidate_dir = candidate_path.parent
        for name, metadata in candidate["output_files"].items():
            path = candidate_dir / name
            if path.stat().st_size != metadata["size_bytes"] or compute_file_hash(path) != metadata["sha256"]:
                raise RuntimeError(f"Candidate artifact changed: {path}")
    manifest = {
        "schema_version": 1, "algorithm": "byte_level_bpe", "config": serializable_config,
        "data_fingerprint": source["data_fingerprint"], "phase01_manifest_sha256": phase_manifest_hash,
        "training_sample": reference_sample, "evaluation_corpus": reference_dev, "candidates": candidates,
        "versions": environment, "started_at_utc": started_at,
        "elapsed_seconds": time.perf_counter() - started,
        "resources": {"process_peak_working_set_bytes": _peak_working_set(), "scope": "process_lifetime_high_water_mark"},
        "validation": {"candidate_count": len(rows), "candidate_artifacts_verified": True,
                       "training_samples_equal": True, "dev_corpora_equal": True,
                       "phase01_inputs_unchanged": True, "test_not_opened": True},
        "output_files": _output_files(output),
    }
    write_json(output / "manifest.json", manifest)
    print(f"[Tokenizer] Completed {len(rows)} candidates: {output}", flush=True)
    return manifest
