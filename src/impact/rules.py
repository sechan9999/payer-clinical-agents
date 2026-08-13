"""Operational-impact scoring: rules over structured claims, not the LLM.

Auditable and back-testable. A policy change maps to a rule that selects the affected
claims; impact is the count and dollars at risk, ranked so teams work the biggest first.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

import pandas as pd


@dataclass
class ImpactRule:
    name: str
    triggers: List[str]                 # keywords that connect a policy change to this rule
    predicate: Callable[[pd.DataFrame], pd.Series]  # selects affected claims
    note: str

    def matches(self, change_text: str) -> bool:
        t = change_text.lower()
        return any(kw.lower() in t for kw in self.triggers)


@dataclass
class ImpactItem:
    rule: str
    affected_claims: int
    dollars_at_risk: float
    note: str
    example_claim_ids: List[str]


def _imaging_needs_auth(df: pd.DataFrame) -> pd.Series:
    return (df["service_line"] == "Imaging") & (df["prior_auth_obtained"] == 0)


def _biologic_step_therapy(df: pd.DataFrame) -> pd.Series:
    return (df["procedure"] == "Biologic") & (df["prior_auth_obtained"] == 0)


DEFAULT_RULES: List[ImpactRule] = [
    ImpactRule(
        name="advanced_imaging_prior_auth",
        triggers=["imaging", "MRI", "CT scan"],  # specific to imaging, not any prior-auth text
        predicate=_imaging_needs_auth,
        note="Imaging billed without pre-approval would now be denied.",
    ),
    ImpactRule(
        name="biologic_step_therapy",
        triggers=["biologic", "step therapy", "specialty drug"],
        predicate=_biologic_step_therapy,
        note="Biologics dispensed without step therapy now require review.",
    ),
]


def assess_impact(change_text: str, claims: pd.DataFrame,
                  rules: List[ImpactRule] = None) -> List[ImpactItem]:
    """Score the operational impact of one policy change against the claims book."""
    rules = rules if rules is not None else DEFAULT_RULES
    required = {"service_line", "procedure", "prior_auth_obtained", "allowed_amount", "claim_id"}
    missing = required - set(claims.columns)
    if missing:
        raise ValueError(f"claims missing columns: {sorted(missing)}")

    items: List[ImpactItem] = []
    for rule in rules:
        if not rule.matches(change_text):
            continue
        hit = claims[rule.predicate(claims)]
        if hit.empty:
            continue
        items.append(ImpactItem(
            rule=rule.name,
            affected_claims=int(len(hit)),
            dollars_at_risk=round(float(hit["allowed_amount"].sum()), 2),
            note=rule.note,
            example_claim_ids=hit["claim_id"].head(3).tolist(),
        ))
    items.sort(key=lambda it: it.dollars_at_risk, reverse=True)  # priority = dollars
    return items
