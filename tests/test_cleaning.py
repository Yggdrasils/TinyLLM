"""Cleaning must preserve language content and remain idempotent."""

import pytest

from llm.data.cleaning import is_valid_text, normalize_text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Once upon a time.\r\n\r\nThere was a cat.  ", "Once upon a time.\n\nThere was a cat."),
        ("\tHello,  WORLD!\tword\rnext\n中文 café  ", "Hello,  WORLD!\tword\nnext\n中文 café"),
        ("Ａbc  é", "Ａbc  é"),
        ("\r\n\t ", ""),
        ("", ""),
    ],
)
def test_normalization_preserves_internal_content_and_is_idempotent(raw, expected):
    assert normalize_text(raw) == expected
    assert normalize_text(normalize_text(raw)) == expected


@pytest.mark.parametrize("text", ["", " \n\t\r", "\u2003"])
def test_empty_text_is_invalid(text):
    assert not is_valid_text(text)


@pytest.mark.parametrize("text", ["a", "  !  ", " 中文\n"])
def test_nonempty_text_is_valid(text):
    assert is_valid_text(text)
