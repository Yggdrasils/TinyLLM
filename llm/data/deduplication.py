"""Exact UTF-8 content hashes and a stateful membership index."""

import hashlib


def compute_content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class DeduplicationIndex:
    """Track hashes; retention priority and split policy belong to the caller."""

    def __init__(self) -> None:
        self._hashes: set[str] = set()

    def contains(self, content_hash: str) -> bool:
        return content_hash in self._hashes

    def add(self, content_hash: str) -> None:
        self._hashes.add(content_hash)

    def __len__(self) -> int:
        return len(self._hashes)
