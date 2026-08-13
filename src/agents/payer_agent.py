"""Payer Intelligence Agent.

Pipeline: versioned ingestion -> diff (what changed) -> grounded read with citations
(abstains when uncovered) -> rule-based operational impact -> dollar-ranked queue.
Consequential actions route to the human-decides queue via the Guardrail.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import pandas as pd

from ..governance import ActionKind, Verdict
from ..impact import ImpactItem, assess_impact
from ..rag import PolicyDoc, Retriever, SectionChange, diff_policies, ingest_policy
from ..rag.diff import material_changes
from .base import BaseAgent


@dataclass
class PayerFinding:
    change: SectionChange
    impact: List[ImpactItem]
    verdict: Verdict

    @property
    def dollars_at_risk(self) -> float:
        return round(sum(i.dollars_at_risk for i in self.impact), 2)


class PayerIntelligenceAgent(BaseAgent):
    name = "payer_intelligence"

    def __init__(self, guardrail=None, abstain_threshold: float = 0.10):
        super().__init__(guardrail)
        self.retriever = Retriever(abstain_threshold=abstain_threshold)
        self.prior: PolicyDoc | None = None
        self.current: PolicyDoc | None = None
        self._changes: List[SectionChange] = []

    # 1. Versioned ingestion -------------------------------------------------
    def ingest_versions(self, prior_path: str | Path, current_path: str | Path) -> "PayerIntelligenceAgent":
        self.prior = ingest_policy(prior_path)
        self.current = ingest_policy(current_path)
        if not self.current.chunks:
            raise ValueError("current policy produced no chunks")
        self.retriever.index(self.current.chunks)     # answer from the current policy
        self._changes = diff_policies(self.prior, self.current)
        return self

    # 2. What changed --------------------------------------------------------
    def what_changed(self) -> List[SectionChange]:
        return material_changes(self._changes)

    # 3. Grounded read -------------------------------------------------------
    def ask(self, query: str, k: int = 3):
        if self.current is None:
            raise RuntimeError("no policy ingested; call ingest_versions() first")
        ans = self.retriever.answer(query, k=k)
        verdict = self.guardrail.evaluate(
            agent=self.name, action=f"answer: {query}", kind=ActionKind.ADVISORY,
            confidence=ans.confidence, citations=ans.citations, abstained=ans.abstained,
        )
        return ans, verdict

    # 4. Impact + priority queue --------------------------------------------
    def assess_impact_of_changes(self, claims: pd.DataFrame) -> List[PayerFinding]:
        findings: List[PayerFinding] = []
        for change in self.what_changed():
            change_text = f"{change.section} {' '.join(change.added_sentences)}"
            impact = assess_impact(change_text, claims)
            if not impact:
                continue
            dollars = sum(i.dollars_at_risk for i in impact)
            # Acting on a policy change (queueing disputes / provider outreach) is consequential.
            verdict = self.guardrail.evaluate(
                agent=self.name,
                action=f"prioritize action on '{change.section}' (${dollars:,.0f} at risk)",
                kind=ActionKind.CONSEQUENTIAL,
                confidence=0.95, citations=[f"{self.current.source} §{change.section}"],
            )
            findings.append(PayerFinding(change=change, impact=impact, verdict=verdict))
        findings.sort(key=lambda f: f.dollars_at_risk, reverse=True)
        return findings
