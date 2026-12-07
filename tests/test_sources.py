"""Boundary, streaming and provenance behavior for arbitrary delimited text."""

import pytest

from llm.data.records import RawDocument
from llm.data.sources import create_source, read_delimited_text


def read(path, separator="<END>"):
    return read_delimited_text(
        path, separator=separator, source_name="sample-v1", source_split="train"
    )


def test_multiline_records_multiple_and_consecutive_separators(tmp_path):
    path = tmp_path / "source.txt"
    path.write_bytes(b"first\r\n\r\nparagraph<END>second<END><END>last\r\n")
    documents = list(read(path))
    assert [doc.text for doc in documents] == [
        "first\r\n\r\nparagraph", "second", "", "last\r\n"
    ]
    assert [doc.source_id for doc in documents] == [
        f"sample-v1:train:{index:08d}" for index in range(1, 5)
    ]
    assert all(doc.source_split == "train" for doc in documents)
    assert list(read(path)) == documents


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", []),
        (" \n\t", []),
        ("one", ["one"]),
        ("one<END>", ["one"]),
        ("one<END> \r\n\t", ["one"]),
        ("<END><END>", ["", ""]),
        ("<END>tail", ["", "tail"]),
        ("one<END> \n<END>", ["one", " \n"]),
    ],
)
def test_end_of_file_and_empty_records(tmp_path, text, expected):
    path = tmp_path / "source.txt"
    path.write_bytes(text.encode("utf-8"))
    assert [doc.text for doc in read(path)] == expected


@pytest.mark.parametrize("separator", ["", "\n", "x\r", "a\nb"])
def test_invalid_separator(tmp_path, separator):
    with pytest.raises(ValueError, match="separator"):
        list(read(tmp_path / "source.txt", separator))


def test_strict_decoding(tmp_path):
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"valid<END>\xff")
    with pytest.raises(UnicodeDecodeError):
        list(read(path))


def test_reader_opens_lazily(tmp_path):
    path = tmp_path / "created-later.txt"
    documents = read(path)
    path.write_text("created after iterator", encoding="utf-8")
    assert next(documents).text == "created after iterator"


def test_create_source_uses_generic_separator_and_original_split(tmp_path):
    path = tmp_path / "science.txt"
    path.write_text("Quantum mechanics.===END===A qubit.", encoding="utf-8")
    config = {
        "dataset": {"name": "physics", "version": "2026"},
        "source": {
            "format": "delimited_text", "encoding": "utf-8", "separator": "===END===",
            "files": {"test": {"path": str(path), "source_split": "validation"}},
        },
    }
    assert list(create_source(config, role="test")) == [
        RawDocument("physics-2026:validation:00000001", "Quantum mechanics.", "validation"),
        RawDocument("physics-2026:validation:00000002", "A qubit.", "validation"),
    ]


def test_create_source_rejects_unsupported_format_and_role():
    with pytest.raises(ValueError, match="Unsupported format"):
        create_source({"source": {"format": "parquet"}}, "train")
    with pytest.raises(ValueError, match="Unsupported source role"):
        create_source({"source": {"format": "delimited_text"}}, "dev")
