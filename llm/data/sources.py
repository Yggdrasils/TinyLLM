"""Stream local sources into raw records, without cleaning or partitioning."""

from collections.abc import Iterator
import codecs
from pathlib import Path

from llm.config import resolve_path
from llm.data.records import RawDocument


def read_delimited_text(
    path: Path,
    *,
    separator: str,
    source_name: str,
    source_split: str,
    encoding: str = "utf-8",
) -> Iterator[RawDocument]:
    """Yield delimiter-bounded documents using at most one document buffer.

    Empty records between delimiters are intentional: the cleaning stage counts
    them. A whitespace-only remainder after the final delimiter is not a record.
    Original newline characters are retained for the cleaning component.
    """
    if not isinstance(separator, str) or not separator or "\n" in separator or "\r" in separator:
        raise ValueError("separator must be a nonempty string without newlines")

    fragments: list[str] = []
    index = 0
    with Path(path).open("r", encoding=encoding, errors="strict", newline="") as file:
        for line in file:
            parts = line.split(separator)
            for part in parts[:-1]:
                fragments.append(part)
                index += 1
                yield RawDocument(
                    source_id=f"{source_name}:{source_split}:{index:08d}",
                    text="".join(fragments),
                    source_split=source_split,
                )
                fragments.clear()
            fragments.append(parts[-1])

    remainder = "".join(fragments)
    if remainder.strip():
        yield RawDocument(
            source_id=f"{source_name}:{source_split}:{index + 1:08d}",
            text=remainder,
            source_split=source_split,
        )


def create_source(config: dict, role: str) -> Iterator[RawDocument]:
    """Dispatch the configured raw role to a lazy source reader."""
    source = config["source"]
    if source["format"] != "delimited_text":
        raise ValueError(f"Unsupported format: {source['format']}")
    if role not in ("train", "test"):
        raise ValueError(f"Unsupported source role: {role}")
    separator = source.get("separator")
    if not isinstance(separator, str) or not separator or "\n" in separator or "\r" in separator:
        raise ValueError("source.separator must be nonempty and contain no newlines")
    try:
        codecs.lookup(source.get("encoding", "utf-8"))
    except (LookupError, TypeError) as error:
        raise ValueError("source.encoding is not a supported encoding") from error
    dataset = config["dataset"]
    file_config = source["files"][role]
    return read_delimited_text(
        resolve_path(file_config["path"]),
        separator=source["separator"],
        source_name=f"{dataset['name']}-{dataset['version']}",
        source_split=file_config["source_split"],
        encoding=source.get("encoding", "utf-8"),
    )
