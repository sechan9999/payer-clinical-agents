"""Clinical & Growth Agent.

Cohort identification in member-months (not naive headcounts) -> quality metric ->
service-line utilization/cost trend -> opportunity flag. Recommendations to act are
consequential and route to the human-decides queue.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pandas as pd

from ..governance import ActionKind, Verdict
from .base import BaseAgent


@dataclass
class Cohort:
    label: str
    member_ids: List[str]
    member_months: float
    n_members: int
    claims: int

    def per_1000_mm(self, count: int) -> float:
        return round(1000.0 * count / self.member_months, 2) if self.member_months else 0.0


@dataclass
class GrowthItem:
    service_line: str
    claims: int
    dollars: float
    utilization_per_1000_mm: float


def _member_months(claims: pd.DataFrame) -> float:
    """Sum of enrolled months across unique members (inclusive of both endpoints)."""
    enroll = claims.drop_duplicates("member_id")[["member_id", "enroll_start", "enroll_end"]].copy()
    start = pd.to_datetime(enroll["enroll_start"])
    end = pd.to_datetime(enroll["enroll_end"])
    months = (end.dt.year - start.dt.year) * 12 + (end.dt.month - start.dt.month) + 1
    return float(months.clip(lower=0).sum())


class ClinicalGrowthAgent(BaseAgent):
    name = "clinical_growth"

    def __init__(self, claims: pd.DataFrame, guardrail=None):
        super().__init__(guardrail)
        required = {"member_id", "enroll_start", "enroll_end", "service_line",
                    "condition_code", "allowed_amount", "claim_id"}
        missing = required - set(claims.columns)
        if missing:
            raise ValueError(f"claims missing columns: {sorted(missing)}")
        self.claims = claims.copy()

    # 1. Cohort identification ----------------------------------------------
    def cohort(self, condition_prefix: str, label: str = "") -> Cohort:
        mask = self.claims["condition_code"].str.upper().str.startswith(condition_prefix.upper())
        sub = self.claims[mask]
        members = sorted(sub["member_id"].unique().tolist())
        mm = _member_months(sub)
        return Cohort(
            label=label or f"condition {condition_prefix}*",
            member_ids=members,
            member_months=mm,
            n_members=len(members),
            claims=int(len(sub)),
        )

    # 2. Quality-improvement insight ----------------------------------------
    def followup_rate(self, cohort: Cohort, service_line: str = "Behavioral Health") -> float:
        """Share of cohort members with >=2 visits in a service line — a QI proxy."""
        if not cohort.member_ids:
            return 0.0
        sub = self.claims[
            self.claims["member_id"].isin(cohort.member_ids)
            & (self.claims["service_line"] == service_line)
        ]
        counts = sub.groupby("member_id").size()
        with_followup = int((counts >= 2).sum())
        return round(with_followup / cohort.n_members, 3)

    # 3. Service-line growth -------------------------------------------------
    def service_line_growth(self) -> List[GrowthItem]:
        total_mm = _member_months(self.claims)
        items: List[GrowthItem] = []
        for line, grp in self.claims.groupby("service_line"):
            n = int(len(grp))
            items.append(GrowthItem(
                service_line=str(line),
                claims=n,
                dollars=round(float(grp["allowed_amount"].sum()), 2),
                utilization_per_1000_mm=round(1000.0 * n / total_mm, 2) if total_mm else 0.0,
            ))
        items.sort(key=lambda g: g.dollars, reverse=True)
        return items

    # 4. Opportunity flag (recommendation = consequential) ------------------
    def recommend_growth_opportunity(self) -> tuple[GrowthItem, Verdict]:
        growth = self.service_line_growth()
        top = growth[0]
        verdict = self.guardrail.evaluate(
            agent=self.name,
            action=f"recommend service-line investment: {top.service_line} (${top.dollars:,.0f})",
            kind=ActionKind.CONSEQUENTIAL,
            confidence=0.9,
            citations=[f"claims book: {top.service_line}"],
        )
        return top, verdict
