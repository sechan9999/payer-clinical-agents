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
from .synthesis import ABSTAIN_SENTINEL, Synthesizer, get_synthesizer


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
    mode: str = "extractive"     # which synthesizer produced the text
    note: str = ""               # fallback / diagnostic note, if any


class Retriever:
    def __init__(self, abstain_threshold: float = 0.10,
                 synthesizer: Optional[Synthesizer] = None):
        self.abstain_threshold = abstain_threshold
        self.synthesizer = synthesizer or get_synthesizer()
        self._chunks: List[Chunk] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._matrix = None

    @property
    def mode(self) -> str:
        return self.synthesizer.name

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
        """Grounded answer. Retrieval decides grounding + abstention *before* any
        synthesis, so the LLM (when enabled) never invents policy — it only rewords
        retrieved passages. Any synthesis failure falls back to extractive text."""
        r = self.retrieve(query, k=k)
        note = getattr(self.synthesizer, "fallback_reason", "") or ""
        if r.abstained:
            return Answer(
                query=query,
                text=f"{ABSTAIN_SENTINEL} (abstained)",
                citations=[], confidence=r.confidence, abstained=True,
                mode=self.synthesizer.name, note=note,
            )

        mode = self.synthesizer.name
        try:
            text = self.synthesizer.synthesize(query, r.chunks)
        except Exception as exc:                                   # noqa: BLE001
            text, mode = r.chunks[0].text, "extractive"            # runtime LLM failure
            note = (note + f" | synthesis failed ({type(exc).__name__}); extractive fallback.").strip(" |")

        # An LLM that returns the abstain sentinel is treated as an abstention.
        if text.strip().rstrip(".") == ABSTAIN_SENTINEL.rstrip("."):
            return Answer(query=query, text=f"{ABSTAIN_SENTINEL} (abstained)",
                          citations=[], confidence=r.confidence, abstained=True,
                          mode=mode, note=note)

        return Answer(query=query, text=text, citations=r.citations,
                      confidence=r.confidence, abstained=False, mode=mode, note=note)
