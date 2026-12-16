"""Document loading, chunking and retrieval.

Retrieval is lexical (TF-IDF with word bigrams) so the project runs anywhere with
no embedding service. The `DocIndex.search` interface is the only thing the agent
depends on, so a vector store (pgvector, FAISS) can be dropped in behind it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

SUPPORTED_SUFFIXES = {".md", ".txt"}


@dataclass(frozen=True)
class Chunk:
    id: str          # "<file name>#<n>", used for citations
    source: str      # file name
    heading: str     # nearest markdown heading above the chunk
    text: str


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Split an over-long paragraph on sentence boundaries."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    parts, current = [], ""
    for s in sentences:
        if current and len(current) + len(s) + 1 > max_chars:
            parts.append(current)
            current = s
        else:
            current = f"{current} {s}".strip()
    if current:
        parts.append(current)
    return parts


def chunk_markdown(text: str, source: str, max_chars: int = 900) -> list[Chunk]:
    """Chunk a markdown/text document by heading, then pack paragraphs up to max_chars.

    Every chunk keeps its section heading, so a retrieved passage still says what
    it is about even when read on its own.
    """
    chunks: list[Chunk] = []
    heading = Path(source).stem.replace("-", " ").title()
    buffer: list[str] = []

    def flush():
        if buffer:
            body = "\n\n".join(buffer).strip()
            if body:
                chunks.append(Chunk(f"{source}#{len(chunks) + 1}", source, heading, body))
            buffer.clear()

    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)", block)
        if m:
            # A heading starts a new chunk; text right under it (no blank line) stays with it.
            flush()
            heading = m.group(2).strip()
            block = block.split("\n", 1)[1].strip() if "\n" in block else ""
            if not block:
                continue
        for piece in (_split_long(block, max_chars) if len(block) > max_chars else [block]):
            if sum(len(b) for b in buffer) + len(piece) > max_chars:
                flush()
            buffer.append(piece)
    flush()
    return chunks


class DocIndex:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("No document chunks to index.")
        self.chunks = chunks
        self._by_id = {c.id: c for c in chunks}
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self._matrix = self._vectorizer.fit_transform(f"{c.heading}\n{c.text}" for c in chunks)

    @classmethod
    def from_folder(cls, folder: str | Path, max_chars: int = 900) -> "DocIndex":
        folder = Path(folder)
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
        if not files:
            raise FileNotFoundError(f"No .md or .txt files found in {folder}")
        chunks: list[Chunk] = []
        for path in files:
            chunks += chunk_markdown(path.read_text(encoding="utf-8"), path.name, max_chars)
        return cls(chunks)

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        scores = linear_kernel(self._vectorizer.transform([query]), self._matrix).ravel()
        ranked = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in ranked if scores[i] > 0]

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})
