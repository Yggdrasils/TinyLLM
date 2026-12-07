import hashlib
import io
import json

import pytest

from llm.data.records import Document
from llm.data.storage import compute_file_hash, read_documents, write_document, write_json


def make_document(text="中文故事\n第二段\t🙂", split="train"):
    return Document(
        source_id="corpus:train:00000001", text=text, source_split="train",
        split=split, content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def test_jsonl_round_trip_preserves_unicode_and_internal_whitespace(tmp_path):
    path = tmp_path / "documents.jsonl"
    documents = [make_document(), make_document('A "quote" and \\ slash', "dev")]
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for document in documents:
            write_document(file, document)
    assert list(read_documents(path)) == documents
    content = path.read_bytes()
    assert b"\r\n" not in content
    assert len(content.splitlines()) == 2
    assert "中文故事".encode("utf-8") in content
    assert content.startswith(b'{"source_id":')


def test_document_writer_uses_single_physical_line():
    file = io.StringIO()
    write_document(file, make_document("one\ntwo"))
    assert file.getvalue().count("\n") == 1
    assert json.loads(file.getvalue())["text"] == "one\ntwo"


@pytest.mark.parametrize("record", [
    "not json", "[]", "{}", "\n",
    '{"source_id":1,"text":"a","source_split":"train","split":"train","content_hash":"' + "a" * 64 + '"}',
    '{"source_id":"a","text":"a","source_split":"train","split":"bad","content_hash":"' + "a" * 64 + '"}',
    '{"source_id":"a","text":"a","source_split":"train","split":"train","content_hash":"short"}',
])
def test_invalid_record_reports_location(tmp_path, record):
    path = tmp_path / "bad.jsonl"
    file = io.StringIO()
    write_document(file, make_document())
    path.write_text(file.getvalue() + record, encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2: invalid document"):
        list(read_documents(path))


def test_read_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_bytes(b"")
    assert list(read_documents(path)) == []


def test_write_json_is_deterministic_and_preserves_existing_file_on_error(tmp_path):
    path = tmp_path / "manifest.json"
    write_json(path, {"z": "你好", "a": [1, None]})
    original = path.read_bytes()
    write_json(path, {"a": [1, None], "z": "你好"})
    assert path.read_bytes() == original
    assert b"\r\n" not in original
    assert json.loads(original) == {"a": [1, None], "z": "你好"}
    with pytest.raises(ValueError):
        write_json(path, {"invalid": float("nan")})
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_file_hash_uses_exact_bytes_across_multiple_chunks(tmp_path):
    path = tmp_path / "large.bin"
    content = bytes(range(256)) * 10001
    path.write_bytes(content)
    assert compute_file_hash(path) == hashlib.sha256(content).hexdigest()
    path.write_bytes(b"")
    assert compute_file_hash(path) == hashlib.sha256(b"").hexdigest()
