"""Governance layer: allow / warn / block decision table, evidence log, human queue.

Every agent output passes through a Guardrail. Advisory reads can flow; consequential
actions (a dispute filing, a recommendation to act) are always routed to a human,
never auto-executed. Low-confidence or PHI-exposing outputs are blocked or flagged.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class ActionKind(str, Enum):
    ADVISORY = "advisory"          # informational read, low risk
    CONSEQUENTIAL = "consequential"  # would change state / drive an action


@dataclass
class Evidence:
    timestamp: str
    agent: str
    action: str
    kind: ActionKind
    decision: str            # allow | warn | block
    confidence: float
    citations: List[str]
    reason: str
    needs_human: bool


@dataclass
class Verdict:
    decision: str            # allow | warn | block
    needs_human: bool
    reason: str
    evidence: Evidence


@dataclass
class HumanQueue:
    """The 'human decides' queue — consequential items wait here for approval."""
    items: List[Evidence] = field(default_factory=list)

    def add(self, ev: Evidence) -> None:
        self.items.append(ev)

    def pending(self) -> List[Evidence]:
        return [e for e in self.items if e.needs_human]


class Guardrail:
    def __init__(self, abstain_threshold: float = 0.10, log: Optional[List[Evidence]] = None,
                 queue: Optional[HumanQueue] = None):
        self.abstain_threshold = abstain_threshold
        self.log: List[Evidence] = log if log is not None else []
        self.queue = queue if queue is not None else HumanQueue()

    def evaluate(self, *, agent: str, action: str, kind: ActionKind,
                 confidence: float, citations: List[str],
                 abstained: bool = False, phi_exposed: bool = False) -> Verdict:
        if phi_exposed:
            decision, needs_human, reason = "block", True, "output exposes PHI without authorization"
        elif abstained or confidence < self.abstain_threshold:
            decision, needs_human, reason = "block", False, "insufficient grounding — abstained"
        elif kind is ActionKind.CONSEQUENTIAL:
            decision, needs_human, reason = "warn", True, "consequential action requires human approval"
        else:
            decision, needs_human, reason = "allow", False, "advisory output within policy"

        ev = Evidence(
            timestamp=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            agent=agent, action=action, kind=kind, decision=decision,
            confidence=round(confidence, 3), citations=list(citations),
            reason=reason, needs_human=needs_human,
        )
        self.log.append(ev)
        if needs_human:
            self.queue.add(ev)
        return Verdict(decision=decision, needs_human=needs_human, reason=reason, evidence=ev)
