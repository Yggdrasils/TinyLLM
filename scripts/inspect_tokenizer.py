"""Inspect a frozen tokenizer's byte-level fragments, IDs and roundtrip."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm.config import resolve_path
from llm.tokenization.tokenizer import BPETokenizer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True, help="Authoritative tokenizer.json")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text", help="Literal body text, retaining whitespace")
    inputs.add_argument("--file", type=Path, help="Read body text from a UTF-8 file")
    args = parser.parse_args(argv)
    if args.file is not None:
        with resolve_path(args.file).open("r", encoding="utf-8", errors="strict", newline="") as file:
            text = file.read()
    else:
        text = args.text
    tokenizer = BPETokenizer.load(resolve_path(args.tokenizer))
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    report = {
        "text": text,
        "pre_tokens": tokenizer.pre_tokenize(text),
        "tokens": [tokenizer.id_to_token(token_id) for token_id in ids],
        "ids": ids,
        "body_token_count": len(ids),
        "bytes_per_token": len(text.encode("utf-8")) / len(ids) if ids else None,
        "characters_per_token": len(text) / len(ids) if ids else None,
        "decoded": decoded,
        "roundtrip": decoded == text,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
