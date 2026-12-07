"""General configuration loading must not depend on the shell directory."""

from dataclasses import FrozenInstanceError

import pytest

from llm.config import PROJECT_ROOT, load_config, resolve_path
from llm.data.records import Document, RawDocument


def test_resolve_path_and_config_are_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_path("configs/data.yaml") == PROJECT_ROOT / "configs" / "data.yaml"
    assert resolve_path(tmp_path / "arbitrary.txt") == tmp_path / "arbitrary.txt"
    config = load_config("configs/data.yaml")
    assert config["dataset"]["version"] == "V2-GPT4"
    assert config["source"]["files"]["test"]["source_split"] == "validation"


@pytest.mark.parametrize("contents", ["", "- list\n- values", "42"])
def test_config_requires_a_mapping(tmp_path, contents):
    path = tmp_path / "config.yaml"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(path)


def test_document_records_are_immutable_and_have_distinct_fields():
    raw = RawDocument("source:train:1", "hello", "train")
    final = Document(raw.source_id, raw.text, raw.source_split, "dev", "0" * 64)
    assert not hasattr(raw, "split")
    assert final.split == "dev"
    with pytest.raises(FrozenInstanceError):
        raw.text = "changed"
