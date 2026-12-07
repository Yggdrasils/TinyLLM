"""Dataset-independent document records shared by preparation components."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RawDocument:
    source_id: str
    text: str
    source_split: str


@dataclass(frozen=True)
class Document:
    source_id: str
    text: str
    source_split: str
    split: str
    content_hash: str
