import pytest

from pdf_summarizer.chunking import chunk_words


def test_short_text_is_one_chunk():
    assert chunk_words("a b c", max_words=10) == ["a b c"]


def test_empty_text():
    assert chunk_words("   ") == []


def test_chunks_respect_size_and_overlap():
    words = [f"w{i}" for i in range(25)]
    chunks = chunk_words(" ".join(words), max_words=10, overlap=2)
    assert all(len(c.split()) <= 10 for c in chunks)
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]  # overlap carried over
    # every word appears in some chunk
    assert set(words) == {w for c in chunks for w in c.split()}


def test_no_trailing_duplicate_chunk():
    chunks = chunk_words(" ".join(["x"] * 10), max_words=10, overlap=2)
    assert len(chunks) == 1


@pytest.mark.parametrize("max_words,overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_arguments(max_words, overlap):
    with pytest.raises(ValueError):
        chunk_words("a b", max_words=max_words, overlap=overlap)
