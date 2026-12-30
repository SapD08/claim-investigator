"""Search inside one policy. The customer's own policy is known, so we never mix policies."""
import hashlib
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .config import EMBEDDING_MODEL, INDEX_DIR


def tokenize(text: str) -> list[str]:
    """Lower-case words, keeping clause numbers such as 4.23 in one piece."""
    return re.findall(r"\d+(?:\.\d+)+|[a-z0-9]+", text.lower())


def load_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_chunks(model, chunks: list[Chunk]):
    """Embed the chunks, or reuse the saved vectors if the same text was embedded before."""
    texts = [c.text for c in chunks]
    key = hashlib.sha256("\n".join([EMBEDDING_MODEL, *texts]).encode()).hexdigest()[:16]
    saved = INDEX_DIR / f"{chunks[0].doc_id}-{key}.npy"
    if saved.exists():
        return np.load(saved)
    vectors = model.encode(texts, normalize_embeddings=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(saved, vectors)
    return vectors


class KeywordSearch:
    """BM25: ranks chunks by the words they share with the query."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        scores = self.bm25.get_scores(tokenize(query))
        best = sorted(range(len(self.chunks)), key=lambda i: -scores[i])[:k]
        return [self.chunks[i] for i in best]


class VectorSearch:
    """BGE embeddings: ranks chunks by meaning. This is the plain-RAG baseline."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, chunks: list[Chunk], model=None):
        self.chunks = chunks
        self.model = model or load_embedding_model()
        self.vectors = embed_chunks(self.model, chunks)

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        vector = self.model.encode([self.QUERY_PREFIX + query], normalize_embeddings=True)[0]
        scores = self.vectors @ vector
        best = sorted(range(len(self.chunks)), key=lambda i: -scores[i])[:k]
        return [self.chunks[i] for i in best]


class HybridSearch:
    """Both searches together: a chunk scores by its places in the two rankings (reciprocal rank fusion)."""

    def __init__(self, chunks: list[Chunk], model=None):
        self.searchers = [KeywordSearch(chunks), VectorSearch(chunks, model)]

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        scores: dict[Chunk, float] = {}
        for searcher in self.searchers:
            for place, chunk in enumerate(searcher.search(query, len(searcher.chunks)), 1):
                scores[chunk] = scores.get(chunk, 0) + 1 / (60 + place)
        return sorted(scores, key=lambda chunk: -scores[chunk])[:k]
