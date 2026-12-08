"""Frozen Hugging Face Byte-level BPE with explicit body/control boundaries."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<user>", "<assistant>"]
SPECIAL_NAMES = ["PAD", "BOS", "EOS", "USER", "ASSISTANT"]


def _check_model(model: dict) -> None:
    if (not isinstance(model, dict) or model.get("type") != "BPE"
            or model.get("unk_token") is not None or model.get("dropout") is not None
            or model.get("continuing_subword_prefix") is not None
            or model.get("end_of_word_suffix") is not None
            or model.get("byte_fallback", False) or model.get("ignore_merges", False)
            or model.get("fuse_unk", False)):
        raise ValueError("Unsupported tokenizer pipeline: expected fixed ByteLevel BPE model")


def _check_text(text: str, position: str) -> None:
    if not isinstance(text, str):
        raise ValueError(f"{position}: expected a text string")
    for token in SPECIAL_TOKENS:
        if token in text:
            raise ValueError(f"{position}: reserved token literal {token!r} in body text")
    try:
        text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise ValueError(f"{position}: text must be valid Unicode") from error


class BPETokenizer:
    """Train once, then expose encoding and serialization without mutation APIs.

    ``tokenizer.json`` is the authoritative artifact. Exported vocab/merges are
    inspection aids and do not contain the full text-processing pipeline.
    """

    def __init__(self, backend: Tokenizer) -> None:
        self.__backend = backend
        self._validate_pipeline()

    def _validate_pipeline(self) -> None:
        state = json.loads(self.__backend.to_str())
        model = state["model"]
        _check_model(model)
        pre = state.get("pre_tokenizer") or {}
        decoder = state.get("decoder") or {}
        if (state.get("normalizer") is not None
                or state.get("post_processor") is not None or state.get("padding") is not None
                or state.get("truncation") is not None or pre.get("type") != "ByteLevel"
                or pre.get("add_prefix_space") is not False or pre.get("use_regex") is not True
                or decoder.get("type") != "ByteLevel"):
            raise ValueError("Unsupported tokenizer pipeline: expected fixed lossless ByteLevel BPE")
        vocab = self.__backend.get_vocab()
        if set(vocab.values()) != set(range(len(vocab))):
            raise ValueError("Vocabulary IDs must be contiguous")
        for token_id, token in enumerate(SPECIAL_TOKENS):
            if vocab.get(token) != token_id:
                raise ValueError(f"Special token {token!r} must have ID {token_id}")
        added = state.get("added_tokens", [])
        if (len(added) != 5 or any(not item["special"] or item["content"] != SPECIAL_TOKENS[item["id"]]
                or item.get("lstrip") or item.get("rstrip") or item.get("single_word")
                or item.get("normalized")
                for item in added if item["id"] in range(5))
                or {item["id"] for item in added} != set(range(5))):
            raise ValueError("Expected exactly the five fixed special token registrations")
        if not set(pre_tokenizers.ByteLevel.alphabet()) <= vocab.keys():
            raise ValueError("Tokenizer must cover all 256 base bytes")
        self.__base_ids = {vocab[token] for token in pre_tokenizers.ByteLevel.alphabet()}
        self.__details = {"actual_vocab_size": len(vocab), "merge_count": len(model["merges"]),
                          "base_byte_count": 256, "special_token_count": 5}

    @classmethod
    def train(
        cls, texts: Iterable[str | list[str]], *, vocab_size: int, min_frequency: int,
        special_tokens: list[str], show_progress: bool = True,
    ) -> BPETokenizer:
        """Learn only from the provided independent documents or text batches."""
        if type(vocab_size) is not int or vocab_size < 261:
            raise ValueError("vocab_size must be an integer >= 261")
        if type(min_frequency) is not int or min_frequency <= 0:
            raise ValueError("min_frequency must be a positive integer")
        if special_tokens != SPECIAL_TOKENS:
            raise ValueError("special_tokens must match the five fixed tokens in order")
        if isinstance(texts, (str, bytes)):
            raise ValueError("texts must be an iterable of documents or batches")
        nonempty_count = 0

        def checked() -> Iterable[str | list[str]]:
            nonlocal nonempty_count
            for index, item in enumerate(texts, 1):
                batch = [item] if isinstance(item, str) else item
                if not isinstance(batch, list):
                    raise ValueError(f"Input {index}: expected a string or list of strings")
                for offset, text in enumerate(batch, 1):
                    _check_text(text, f"Input {index}, document {offset}")
                    nonempty_count += bool(text)
                yield batch

        backend = Tokenizer(models.BPE(unk_token=None, dropout=None))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size, min_frequency=min_frequency,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=special_tokens, show_progress=show_progress,
        )
        backend.train_from_iterator(checked(), trainer=trainer)
        if not nonempty_count:
            raise ValueError("Training corpus is empty or has no effective text")
        return cls(backend)

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        """Load the complete immutable pipeline from authoritative JSON."""
        # Incompatible affix settings can panic inside the native BPE loader;
        # reject unsupported model flags before passing them across that boundary.
        with Path(path).open("r", encoding="utf-8", errors="strict") as file:
            state = json.load(file)
        if not isinstance(state, dict):
            raise ValueError("Tokenizer JSON must be an object")
        _check_model(state.get("model"))
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: str | Path) -> None:
        """Export the full pipeline and inspection artifacts without overwriting."""
        path = Path(path)
        paths = [path, *(path.parent / name for name in ("vocab.json", "merges.txt", "special_tokens.json"))]
        if len(set(paths)) != 4:
            raise ValueError("Authoritative JSON must have a distinct filename")
        for target in paths:
            if target.exists():
                raise FileExistsError(f"Refusing to overwrite tokenizer artifact: {target}")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.__backend.model.save(str(path.parent))
        specials = {name: {"token": token, "id": self.token_to_id(token)}
                    for name, token in zip(SPECIAL_NAMES, SPECIAL_TOKENS)}
        with (path.parent / "special_tokens.json").open("w", encoding="utf-8", newline="\n") as file:
            json.dump(specials, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")
        self.__backend.save(str(path))

    def encode(self, text: str) -> list[int]:
        """Encode body text exactly, with no automatic structure, padding or trim."""
        _check_text(text, "Input")
        return self.__backend.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Encode independent documents through the native batched backend."""
        if not isinstance(texts, list):
            raise ValueError("texts must be a list of strings")
        for index, text in enumerate(texts, 1):
            _check_text(text, f"Input {index}")
        return [encoding.ids for encoding in self.__backend.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        """Decode the complete byte stream; arbitrary IDs may yield replacement characters."""
        if any(type(item) is not int or not 0 <= item < self.vocab_size for item in ids):
            raise ValueError("Token IDs must be integers within the actual vocabulary")
        return self.__backend.decode(ids, skip_special_tokens=skip_special_tokens)

    def token_to_id(self, token: str) -> int | None:
        return self.__backend.token_to_id(token)

    def id_to_token(self, token_id: int) -> str | None:
        if type(token_id) is not int or not 0 <= token_id < self.vocab_size:
            return None
        return self.__backend.id_to_token(token_id)

    def get_vocab(self) -> dict[str, int]:
        return self.__backend.get_vocab()

    @property
    def vocab_size(self) -> int:
        return self.__backend.get_vocab_size()

    @property
    def special_token_ids(self) -> set[int]:
        return set(range(5))

    @property
    def base_byte_ids(self) -> set[int]:
        return self.__base_ids.copy()

    def pre_tokenize(self, text: str) -> list[tuple[str, tuple[int, int]]]:
        """Observe library pre-tokenization without learning or changing state."""
        _check_text(text, "Input")
        return self.__backend.pre_tokenizer.pre_tokenize_str(text)

    def model_details(self) -> dict[str, int]:
        return self.__details.copy()

    def fingerprint(self) -> str:
        """Hash canonical model state to detect changes independently of file layout."""
        state = json.loads(self.__backend.to_str())
        payload = json.dumps(state, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
