"""Known SHA-256 vectors and set membership, independent of split policy."""

from llm.data.deduplication import DeduplicationIndex, compute_content_hash


def test_sha256_known_vectors():
    assert compute_content_hash("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert compute_content_hash("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert compute_content_hash("你好") == compute_content_hash("你好")
    assert compute_content_hash("你好") != compute_content_hash("你好 ")


def test_index_is_unique_and_instances_are_independent():
    first, second = DeduplicationIndex(), DeduplicationIndex()
    digest = compute_content_hash("a document")
    assert not first.contains(digest)
    first.add(digest)
    first.add(digest)
    assert len(first) == 1
    assert first.contains(digest)
    assert not second.contains(digest)
    assert len(second) == 0
