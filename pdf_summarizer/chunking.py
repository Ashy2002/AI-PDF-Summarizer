from __future__ import annotations


def chunk_words(text: str, max_words: int = 1500, overlap: int | None = None) -> list[str]:
    """Split text into chunks of at most `max_words` words.

    Consecutive chunks share `overlap` words so a sentence cut at a boundary
    still appears whole in one of them. By default the overlap is 10% of the
    chunk size, capped at 100 words.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap is None:
        overlap = min(100, max_words // 10)
    if not 0 <= overlap < max_words:
        raise ValueError("overlap must be >= 0 and smaller than max_words")

    words = text.split()
    if not words:
        return []
    step = max_words - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks
