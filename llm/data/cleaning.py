"""Minimal, deterministic natural-language text normalization."""


def normalize_text(text: str) -> str:
    """Normalize line endings and trim edges, preserving internal content."""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def is_valid_text(text: str) -> bool:
    """Return whether text contains any non-whitespace character."""
    return bool(text.strip())
