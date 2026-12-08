"""Inspect CLI preserves literal input and reports actual frozen encodings."""

import json

import pytest

from llm.tokenization.tokenizer import BPETokenizer, SPECIAL_TOKENS
from scripts.inspect_tokenizer import main


@pytest.fixture
def tokenizer_path(tmp_path):
    tokenizer = BPETokenizer.train(
        ["Hello, world! Hello, world!", "A little story. A little story."],
        vocab_size=300, min_frequency=2, special_tokens=SPECIAL_TOKENS,
        show_progress=False,
    )
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    return path


def test_text_report_matches_actual_encoding_and_unicode_rates(tokenizer_path, capsys):
    text = "  Hello, \u91cf\u5b50\U0001f600!  "
    main(["--tokenizer", str(tokenizer_path), "--text", text])
    report = json.loads(capsys.readouterr().out)
    tokenizer = BPETokenizer.load(tokenizer_path)
    ids = tokenizer.encode(text)
    assert report["text"] == report["decoded"] == text
    assert report["roundtrip"] is True
    assert report["ids"] == ids
    assert report["tokens"] == [tokenizer.id_to_token(token_id) for token_id in ids]
    assert report["pre_tokens"] == json.loads(json.dumps(tokenizer.pre_tokenize(text)))
    assert report["body_token_count"] == len(ids)
    assert report["bytes_per_token"] == pytest.approx(len(text.encode("utf-8")) / len(ids))
    assert report["characters_per_token"] == pytest.approx(len(text) / len(ids))


def test_empty_text_has_no_tokens_and_null_rates(tokenizer_path, capsys):
    main(["--tokenizer", str(tokenizer_path), "--text", ""])
    report = json.loads(capsys.readouterr().out)
    assert report["text"] == report["decoded"] == ""
    assert report["ids"] == report["tokens"] == report["pre_tokens"] == []
    assert report["body_token_count"] == 0
    assert report["bytes_per_token"] is None
    assert report["characters_per_token"] is None
    assert report["roundtrip"] is True


def test_file_keeps_crlf_tabs_and_boundary_spaces(tokenizer_path, tmp_path, capsys):
    path = tmp_path / "body.txt"
    content = "  Hello,\r\n\r\nworld!\t \r\n"
    path.write_bytes(content.encode("utf-8"))
    main(["--tokenizer", str(tokenizer_path), "--file", str(path)])
    report = json.loads(capsys.readouterr().out)
    assert report["text"] == report["decoded"] == content
    assert report["roundtrip"] is True


@pytest.mark.parametrize("special", SPECIAL_TOKENS)
def test_literal_control_strings_are_rejected(tokenizer_path, special, capsys):
    with pytest.raises(ValueError, match="reserved"):
        main(["--tokenizer", str(tokenizer_path), "--text", f"body {special} text"])
    assert capsys.readouterr().out == ""


def test_file_uses_strict_utf8_decoding(tokenizer_path, tmp_path):
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"hello\xff")
    with pytest.raises(UnicodeDecodeError):
        main(["--tokenizer", str(tokenizer_path), "--file", str(path)])


@pytest.mark.parametrize("arguments", [
    [],
    ["--tokenizer", "unused.json"],
    ["--text", "hello"],
    ["--tokenizer", "unused.json", "--text", "hello", "--file", "unused.txt"],
])
def test_required_and_exclusive_arguments(arguments, capsys):
    with pytest.raises(SystemExit) as error:
        main(arguments)
    assert error.value.code == 2
    assert "usage:" in capsys.readouterr().err
