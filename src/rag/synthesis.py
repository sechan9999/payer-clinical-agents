"""Answer synthesis — pluggable, grounded, offline by default.

Two implementations behind one `Synthesizer` protocol:
  • ExtractiveSynthesizer   — returns the retrieved passage verbatim (offline, no key).
  • LangChainLLMSynthesizer — LangChain + an LLM phrases an answer using ONLY the
                              retrieved passages, with citations and a hard abstain rule.

The retrieval + abstention contract is enforced *outside* synthesis (the retriever
abstains before any LLM is called), so the LLM never invents policy — it only
rewords grounded context.

Enable the LLM path:  set PCA_LLM=1 and OPENAI_API_KEY  (pip install -r requirements-llm.txt)
Model override:       PCA_LLM_MODEL=gpt-4o-mini (default)
"""
from __future__ import annotations

import os
from typing import List, Protocol, runtime_checkable

from .ingest import Chunk

ABSTAIN_SENTINEL = "Not covered by the current policy documents."

GROUNDED_PROMPT = (
    "You are a payer-policy assistant. Answer the QUESTION using ONLY the CONTEXT "
    "passages below.\n"
    "- Use only what the context supports; do not use outside knowledge.\n"
    "- Cite the section for each claim in square brackets, e.g. [Advanced Imaging].\n"
    f'- If the context does not answer the question, reply exactly: "{ABSTAIN_SENTINEL}"\n\n'
    "CONTEXT:\n{context}\n\nQUESTION: {query}\nANSWER:"
)


@runtime_checkable
class Synthesizer(Protocol):
    name: str
    def synthesize(self, query: str, chunks: List[Chunk]) -> str: ...


class ExtractiveSynthesizer:
    name = "extractive"
    fallback_reason: str = ""

    def synthesize(self, query: str, chunks: List[Chunk]) -> str:
        return chunks[0].text if chunks else ABSTAIN_SENTINEL


class LangChainLLMSynthesizer:
    """LangChain LCEL chain: prompt | ChatOpenAI | parse. Imported lazily so the
    package is optional and the offline demo never depends on it."""
    name = "langchain-llm"

    def __init__(self, model: str | None = None, temperature: float = 0.0):
        from langchain_openai import ChatOpenAI                     # lazy, optional
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        model = model or os.getenv("PCA_LLM_MODEL", "gpt-4o-mini")
        prompt = ChatPromptTemplate.from_template(GROUNDED_PROMPT)
        llm = ChatOpenAI(model=model, temperature=temperature)
        self._chain = prompt | llm | StrOutputParser()

    def synthesize(self, query: str, chunks: List[Chunk]) -> str:
        context = "\n\n".join(f"[{c.section}] {c.text}" for c in chunks)
        return self._chain.invoke({"context": context, "query": query}).strip()


def get_synthesizer(prefer_llm: bool | None = None) -> Synthesizer:
    """Factory. Returns the LLM synthesizer when explicitly enabled *and* available;
    otherwise the extractive one. Never raises — falls back with a reason attached."""
    if prefer_llm is None:
        prefer_llm = os.getenv("PCA_LLM", "").strip().lower() in {"1", "true", "llm", "on", "yes"}
    if not prefer_llm:
        return ExtractiveSynthesizer()
    try:
        return LangChainLLMSynthesizer()
    except Exception as exc:                                        # noqa: BLE001
        fb = ExtractiveSynthesizer()
        fb.fallback_reason = f"LLM unavailable ({type(exc).__name__}); using extractive."
        return fb
