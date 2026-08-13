"""Grounded retriever: cite the source, abstain below a confidence floor.

Uses TF-IDF cosine so the demo runs offline. The public surface — index(chunks),
retrieve(query), answer(query) — is identical to a Pinecone + embeddings backend;
swap the vectorizer for an Embedder and the matrix for a vector index.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .ingest import Chunk


@dataclass
class RetrievalResult:
    query: str
    chunks: List[Chunk]
    scores: List[float]
    abstained: bool

    @property
    def confidence(self) -> float:
        return round(self.scores[0], 3) if self.scores else 0.0

    @property
    def citations(self) -> List[str]:
        return [c.citation() for c in self.chunks]


@dataclass
class Answer:
    query: str
    text: str
    citations: List[str]
    confidence: float
    abstained: bool


class Retriever:
    def __init__(self, abstain_threshold: float = 0.10):
        self.abstain_threshold = abstain_threshold
        self._chunks: List[Chunk] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix = None

    def index(self, chunks: List[Chunk]) -> "Retriever":
        if not chunks:
            raise ValueError("cannot index an empty chunk set")
        self._chunks = list(chunks)
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(c.text for c in self._chunks)
        return self

    def retrieve(self, query: str, k: int = 3) -> RetrievalResult:
        if self._vectorizer is None:
            raise RuntimeError("retriever not indexed; call index() first")
        q = self._vectorizer.transform([query])
        sims = cosine_similarity(q, self._matrix).ravel()
        order = sims.argsort()[::-1][:k]
        top = [self._chunks[i] for i in order]
        scores = [float(sims[i]) for i in order]
        abstained = not scores or scores[0] < self.abstain_threshold
        return RetrievalResult(query=query, chunks=top, scores=scores, abstained=abstained)

    def answer(self, query: str, k: int = 3) -> Answer:
        """Extractive-grounded answer. Plug an LLM here for synthesis; the
        citation + abstention contract must remain."""
        r = self.retrieve(query, k=k)
        if r.abstained:
            return Answer(
                query=query,
                text="Not covered by the current policy documents. (abstained)",
                citations=[],
                confidence=r.confidence,
                abstained=True,
            )
        return Answer(
            query=query,
            text=r.chunks[0].text,
            citations=r.citations,
            confidence=r.confidence,
            abstained=False,
        )
