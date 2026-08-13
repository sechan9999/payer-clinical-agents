"""End-to-end demo of both agents over the shared governed layer.

Run:  python demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252

from src.governance import Guardrail
from src.agents import PayerIntelligenceAgent, ClinicalGrowthAgent

ROOT = Path(__file__).parent
POLICIES = ROOT / "data" / "policies"
CLAIMS = ROOT / "data" / "claims_demo.csv"


def rule(title: str) -> None:
    print("\n" + "=" * 68 + f"\n  {title}\n" + "=" * 68)


def main() -> None:
    claims = pd.read_csv(CLAIMS)
    shared_guardrail = Guardrail()  # one governance layer, shared evidence log + queue

    # ---------------- Payer Intelligence Agent ----------------------------
    rule("PAYER INTELLIGENCE AGENT")
    payer = PayerIntelligenceAgent(guardrail=shared_guardrail)
    payer.ingest_versions(POLICIES / "prior_authorization_v1.md",
                          POLICIES / "prior_authorization_v2.md")

    print("\n[1] What changed (v1.0 -> v2.0):")
    for ch in payer.what_changed():
        print("   • " + ch.summary())

    print("\n[2] Grounded read (with citations / abstention):")
    for q in ["Do MRI scans need prior authorization now?",
              "Is step therapy required before biologic agents?",
              "What is the copay for dental cleaning?"]:
        ans, verdict = payer.ask(q)
        print(f"   Q: {q}")
        print(f"      A: {ans.text}")
        print(f"      conf={ans.confidence}  decision={verdict.decision}"
              + (f"  cite: {ans.citations[0]}" if ans.citations else "  (abstained)"))

    print("\n[3] Operational impact — dollar-ranked priority queue:")
    for f in payer.assess_impact_of_changes(claims):
        print(f"   ▸ {f.change.section}: ${f.dollars_at_risk:,.0f} at risk"
              f"  [{f.verdict.decision} → human]" )
        for it in f.impact:
            print(f"       - {it.rule}: {it.affected_claims} claims, "
                  f"${it.dollars_at_risk:,.0f}  e.g. {it.example_claim_ids}")

    # ---------------- Clinical & Growth Agent -----------------------------
    rule("CLINICAL & GROWTH AGENT")
    clinical = ClinicalGrowthAgent(claims, guardrail=shared_guardrail)

    coh = clinical.cohort("F3", label="Depressive disorders (F3*)")
    print(f"\n[1] Cohort: {coh.label}")
    print(f"      members={coh.n_members}  member-months={coh.member_months:.0f}  claims={coh.claims}")

    fr = clinical.followup_rate(coh)
    print(f"\n[2] QI insight — behavioral-health follow-up rate: {fr:.0%} of the cohort")

    print("\n[3] Service-line growth (by dollars):")
    for g in clinical.service_line_growth():
        print(f"      {g.service_line:<18} {g.claims:>2} claims  ${g.dollars:>9,.0f}"
              f"  util/1k-mm={g.utilization_per_1000_mm}")

    top, verdict = clinical.recommend_growth_opportunity()
    print(f"\n[4] Opportunity: invest in {top.service_line} "
          f"(${top.dollars:,.0f})  [{verdict.decision} → human]")

    # ---------------- Governance summary ----------------------------------
    rule("GOVERNANCE — human-decides queue")
    pending = shared_guardrail.queue.pending()
    print(f"\n{len(pending)} consequential action(s) awaiting human approval:")
    for ev in pending:
        print(f"   ☐ [{ev.agent}] {ev.action}")
    print(f"\nEvidence log: {len(shared_guardrail.log)} entries recorded "
          f"(every read + action, with citations).")


if __name__ == "__main__":
    main()
