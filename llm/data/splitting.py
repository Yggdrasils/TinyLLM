"""Order-independent content partitioning and independently hashed sampling."""

import hashlib
import math
from numbers import Real


def _validate_ratio(ratio: float) -> None:
    if isinstance(ratio, bool) or not isinstance(ratio, Real) or not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError("ratio must be a finite number in [0, 1]")


def assign_split(content_hash: str, dev_ratio: float) -> str:
    """Map a SHA-256 digest to dev below the ratio threshold, else train."""
    _validate_ratio(dev_ratio)
    value = int(content_hash, 16)
    threshold = int(dev_ratio * (1 << 256))
    return "dev" if value < threshold else "train"


def should_sample(content_hash: str, sample_ratio: float, seed: int) -> bool:
    """Select train records by a seeded hash independent of the split hash."""
    _validate_ratio(sample_ratio)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if sample_ratio == 1.0:
        return True
    if sample_ratio == 0.0:
        return False
    key = f"{seed}:{content_hash}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(key).digest(), "big")
    return value < int(sample_ratio * (1 << 256))
