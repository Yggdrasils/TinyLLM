"""UTF-8 JSONL storage for standardized documents and SHA-256 file hashes."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from dataclasses import asdict, fields
from pathlib import Path
from typing import Iterator, TextIO

from llm.data.records import Document


def read_documents(path: Path) -> Iterator[Document]:
    """Read finalized records, reporting the file and line on invalid JSONL.

    This reader checks the record schema, not the processing policy. The
    preparation pipeline separately verifies text hashes and partition isolation.
    """
    path = Path(path)
    required_fields = {field.name for field in fields(Document)}
    with path.open("r", encoding="utf-8", errors="strict", newline="") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or set(record) != required_fields:
                    raise ValueError("expected exactly the Document fields")
                if any(not isinstance(value, str) for value in record.values()):
                    raise ValueError("all Document fields must be strings")
                if record["split"] not in {"train", "dev", "test"}:
                    raise ValueError("split must be train, dev, or test")
                if re.fullmatch(r"[0-9a-f]{64}", record["content_hash"]) is None:
                    raise ValueError("content_hash must be a lowercase SHA-256 hex digest")
                yield Document(**record)
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}:{line_number}: invalid document: {error}") from error


def write_document(file: TextIO, document: Document) -> None:
    """Write one compact record; open ``file`` with ``newline='\\n'`` for LF."""
    file.write(json.dumps(asdict(document), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    file.write("\n")


def write_json(path: Path, data: dict) -> None:
    """Atomically write deterministic JSON without non-standard NaN values."""
    path = Path(path)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(data, file, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            file.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def compute_file_hash(path: Path) -> str:
    """Return SHA-256 over binary chunks, with bounded file-reading memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
