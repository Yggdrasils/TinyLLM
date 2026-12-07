"""Prepare local text data; run with python -m scripts.prepare_data."""

from __future__ import annotations

import argparse
from pathlib import Path

from llm.config import load_config, resolve_path
from llm.data.prepare import prepare_documents, validate_config
from llm.data.sources import create_source
from llm.data.storage import compute_file_hash


CONFIG_PATH = Path("configs/data.yaml")


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="YAML path, relative to project root")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    validate_config(config)
    train_documents = create_source(config, role="train")
    test_documents = create_source(config, role="test")
    print("[Data Preparation]")
    print(f"Dataset: {config['dataset']['name']}-{config['dataset']['version']}")
    print(f"Output: {resolve_path(config['output']['directory'])}")
    print("Computing raw file fingerprints (read-only)")
    source_files = []
    for role in ("train", "test"):
        entry = config["source"]["files"][role]
        path = resolve_path(entry["path"])
        source_files.append({
            "role": role, "path": str(path), "source_split": entry["source_split"],
            "size_bytes": path.stat().st_size, "sha256": compute_file_hash(path),
        })
    return prepare_documents(
        train_documents=train_documents,
        test_documents=test_documents,
        config=config, source_files=source_files, require_nonempty=True,
    )


if __name__ == "__main__":
    main()
