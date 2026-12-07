"""Dataset-independent statistics for individual Unicode documents."""

from collections import Counter
import math

import numpy as np


class CorpusStatistics:
    """Accumulate text statistics without retaining the document contents.

    Lengths count Unicode code points, words use whitespace splitting, and
    adjacent character pairs never cross a document boundary. Length storage
    grows with the document count; frequency storage grows with the alphabet.
    """

    def __init__(
        self,
        *,
        count_characters: bool = True,
        count_character_pairs: bool = True,
    ) -> None:
        self.count_characters = count_characters
        self.count_character_pairs = count_character_pairs
        self.lengths: list[int] = []
        self.character_counts: Counter[str] = Counter()
        self.pair_counts: Counter[tuple[str, str]] = Counter()
        self.total_characters = 0
        self.total_utf8_bytes = 0
        self.total_words = 0

    def update(self, text: str) -> None:
        """Observe one document; cleaning and filtering belong to the caller."""
        self.lengths.append(len(text))
        self.total_characters += len(text)
        self.total_utf8_bytes += len(text.encode("utf-8"))
        self.total_words += len(text.split())
        if self.count_characters:
            self.character_counts.update(text)
        if self.count_character_pairs:
            self.pair_counts.update(zip(text, text[1:]))

    def finalize(self, top_k: int = 50) -> dict:
        """Return a JSON-compatible snapshot without changing the accumulator.

        Ties in frequency ranks use character order so that results do not
        depend on the order in which distinct documents were observed.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        percentiles = (25, 50, 75, 90, 95, 99)
        length = {
            "min": None,
            "max": None,
            "mean": None,
            "variance": None,
            "std": None,
            "percentiles": {f"p{p}": None for p in percentiles},
        }
        if self.lengths:
            values = np.asarray(self.lengths, dtype=np.int64)
            length.update(
                min=int(values.min()),
                max=int(values.max()),
                mean=float(values.mean()),
                variance=float(values.var(ddof=0)),
                std=float(values.std(ddof=0)),
                percentiles={
                    f"p{p}": float(value)
                    for p, value in zip(percentiles, np.percentile(values, percentiles))
                },
            )

        characters = None
        if self.count_characters:
            total = self.total_characters
            entropy = None
            if total:
                entropy = -math.fsum(
                    (count / total) * math.log2(count / total)
                    for count in self.character_counts.values()
                )
            ranked = sorted(self.character_counts.items(), key=lambda item: (-item[1], item[0]))
            characters = {
                "unique_count": len(self.character_counts),
                "entropy_bits": entropy,
                "top": [
                    {"character": char, "count": count, "frequency": count / total}
                    for char, count in ranked[:top_k]
                ],
            }

        character_pairs = None
        if self.count_character_pairs:
            total_pairs = sum(self.pair_counts.values())
            ranked_pairs = sorted(self.pair_counts.items(), key=lambda item: (-item[1], item[0]))
            character_pairs = {
                "total": total_pairs,
                "unique_count": len(self.pair_counts),
                "top": [
                    {"pair": list(pair), "count": count, "frequency": count / total_pairs}
                    for pair, count in ranked_pairs[:top_k]
                ],
            }

        return {
            "document_count": len(self.lengths),
            "total_characters": self.total_characters,
            "total_utf8_bytes": self.total_utf8_bytes,
            "total_words": self.total_words,
            "length": length,
            "characters": characters,
            "character_pairs": character_pairs,
        }
