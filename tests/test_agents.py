"""Unit tests. Run:  python tests/test_agents.py   (or: pytest tests/)"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.governance import ActionKind, Guardrail          # noqa: E402
from src.impact import assess_impact                      # noqa: E402
from src.rag import ingest_policy, diff_policies, Retriever  # noqa: E402
from src.rag.diff import material_changes                 # noqa: E402
from src.agents import PayerIntelligenceAgent, ClinicalGrowthAgent  # noqa: E402

POLICIES = ROOT / "data" / "policies"
CLAIMS = ROOT / "data" / "claims_demo.csv"


def test_ingest_chunks_carry_version_metadata():
    doc = ingest_policy(POLICIES / "prior_authorization_v2.md")
    assert doc.version == "2.0"
    assert doc.chunks, "expected chunks"
    assert all(c.version == "2.0" for c in doc.chunks)
    assert "v2.0" in doc.chunks[0].citation()


def test_chunk_overlap_preserves_boundary_context():
    doc = ingest_policy(POLICIES / "prior_authorization_v2.md", chunk_size=2, overlap=1)
    imaging = [c for c in doc.chunks if c.section == "Advanced Imaging"]
    assert len(imaging) >= 2  # multi-sentence section splits into overlapping chunks


def test_diff_detects_material_changes():
    prior = ingest_policy(POLICIES / "prior_authorization_v1.md")
    curr = ingest_policy(POLICIES / "prior_authorization_v2.md")
    changed = {c.section for c in material_changes(diff_policies(prior, curr))}
    assert "Advanced Imaging" in changed
    assert "Specialty Drugs" in changed
    assert "Appeals and Disputes" not in changed  # unchanged section stays out


def test_retriever_abstains_when_uncovered():
    doc = ingest_policy(POLICIES / "prior_authorization_v2.md")
    r = Retriever(abstain_threshold=0.10).index(doc.chunks)
    covered = r.answer("Do MRI scans need prior authorization?")
    assert not covered.abstained and covered.citations
    uncovered = r.answer("What is the copay for dental cleaning?")
    assert uncovered.abstained and not uncovered.citations


def test_impact_ranks_by_dollars_and_finds_imaging():
    claims = pd.read_csv(CLAIMS)
    items = assess_impact("Advanced Imaging now requires prior authorization MRI CT", claims)
    assert items and items[0].affected_claims > 0
    assert items[0].dollars_at_risk == max(i.dollars_at_risk for i in items)


def test_guardrail_routes_consequential_to_human():
    g = Guardrail()
    adv = g.evaluate(agent="t", action="read", kind=ActionKind.ADVISORY,
                     confidence=0.8, citations=["x"])
    con = g.evaluate(agent="t", action="file dispute", kind=ActionKind.CONSEQUENTIAL,
                     confidence=0.9, citations=["x"])
    assert adv.decision == "allow" and not adv.needs_human
    assert con.decision == "warn" and con.needs_human
    assert len(g.queue.pending()) == 1


def test_guardrail_blocks_low_confidence():
    g = Guardrail(abstain_threshold=0.10)
    v = g.evaluate(agent="t", action="read", kind=ActionKind.ADVISORY,
                   confidence=0.02, citations=[], abstained=True)
    assert v.decision == "block"


def test_payer_agent_end_to_end():
    claims = pd.read_csv(CLAIMS)
    agent = PayerIntelligenceAgent().ingest_versions(
        POLICIES / "prior_authorization_v1.md", POLICIES / "prior_authorization_v2.md")
    assert agent.what_changed()
    findings = agent.assess_impact_of_changes(claims)
    assert findings and findings[0].dollars_at_risk >= findings[-1].dollars_at_risk
    assert agent.human_queue.pending()  # consequential actions queued


def test_clinical_cohort_member_months_and_growth():
    claims = pd.read_csv(CLAIMS)
    agent = ClinicalGrowthAgent(claims)
    coh = agent.cohort("F3", label="Depression")
    assert coh.n_members > 0 and coh.member_months > 0
    growth = agent.service_line_growth()
    assert growth and growth[0].dollars >= growth[-1].dollars
    top, verdict = agent.recommend_growth_opportunity()
    assert verdict.needs_human  # recommendation awaits human approval


def test_synthesizer_defaults_to_extractive():
    from src.rag import get_synthesizer, ExtractiveSynthesizer
    s = get_synthesizer(prefer_llm=False)
    assert isinstance(s, ExtractiveSynthesizer) and s.name == "extractive"


def test_llm_flag_never_raises_and_falls_back_cleanly():
    from src.rag import get_synthesizer
    s = get_synthesizer(prefer_llm=True)      # no key / package may be absent
    assert hasattr(s, "synthesize")
    assert s.name in {"langchain-llm", "extractive"}
    if s.name == "extractive":                # fell back
        assert getattr(s, "fallback_reason", "")


def test_answer_carries_mode_and_stays_grounded():
    doc = ingest_policy(POLICIES / "prior_authorization_v2.md")
    r = Retriever(abstain_threshold=0.10).index(doc.chunks)
    ans = r.answer("Do MRI scans need prior authorization?")
    assert ans.mode == "extractive" and ans.citations and not ans.abstained


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except Exception as e:  # noqa: BLE001
            print(f"  FAIL  {fn.__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed")
    return passed == len(fns)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
