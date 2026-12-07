"""Mathematical threshold boundaries and deterministic independent sampling."""

import pytest

from llm.data.deduplication import compute_content_hash
from llm.data.splitting import assign_split, should_sample


def test_split_uses_full_hash_and_strict_threshold():
    assert assign_split("0" * 64, 0.5) == "dev"
    assert assign_split("7" + "f" * 63, 0.5) == "dev"
    assert assign_split("8" + "0" * 63, 0.5) == "train"
    assert assign_split("f" * 64, 0.5) == "train"
    assert assign_split("0" * 64, 0.0) == "train"
    assert assign_split("f" * 64, 1.0) == "dev"


def test_split_is_order_independent_and_stable_when_extending_corpus():
    hashes = [compute_content_hash(f"Document {index}") for index in range(200)]
    initial = {digest: assign_split(digest, 0.1) for digest in hashes}
    reversed_result = {digest: assign_split(digest, 0.1) for digest in reversed(hashes)}
    extended = {digest: assign_split(digest, 0.1) for digest in hashes + [compute_content_hash("new")]}
    assert initial == reversed_result
    assert all(extended[digest] == split for digest, split in initial.items())
    assert set(initial.values()) == {"train", "dev"}


def test_sampling_endpoints_reproducibility_seed_and_nested_subsets():
    hashes = [compute_content_hash(f"Document {index}") for index in range(200)]
    assert all(should_sample(digest, 1.0, 42) for digest in hashes)
    assert not any(should_sample(digest, 0.0, 42) for digest in hashes)
    selected = {digest for digest in hashes if should_sample(digest, 0.25, 42)}
    repeated = {digest for digest in reversed(hashes) if should_sample(digest, 0.25, 42)}
    larger = {digest for digest in hashes if should_sample(digest, 0.75, 42)}
    other_seed = {digest for digest in hashes if should_sample(digest, 0.25, 43)}
    assert selected == repeated
    assert 0 < len(selected) < len(hashes)
    assert selected < larger
    assert selected != other_seed


def test_sampling_can_select_dev_hash_region_independently():
    # The smallest content hash always maps to dev, but its rehash can take
    # either sampling decision. This guards against reusing the split hash.
    decisions = {should_sample("0" * 64, 0.5, seed) for seed in range(20)}
    assert decisions == {False, True}


@pytest.mark.parametrize("ratio", [-0.01, 1.01, float("nan"), float("inf"), True, "0.5"])
def test_invalid_ratios(ratio):
    with pytest.raises(ValueError, match="ratio"):
        assign_split("0" * 64, ratio)
    with pytest.raises(ValueError, match="ratio"):
        should_sample("0" * 64, ratio, 42)


@pytest.mark.parametrize("seed", [True, 1.5, "42"])
def test_seed_must_be_an_integer(seed):
    with pytest.raises(ValueError, match="seed"):
        should_sample("0" * 64, 0.5, seed)
