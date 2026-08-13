"""Streamlit dashboard over the Payer Intelligence and Clinical & Growth agents.

Run:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.governance import Guardrail
from src.agents import PayerIntelligenceAgent, ClinicalGrowthAgent

ROOT = Path(__file__).parent
POLICIES = ROOT / "data" / "policies"
CLAIMS = ROOT / "data" / "claims_demo.csv"

# ----------------------------------------------------------------------------
st.set_page_config(page_title="Payer & Clinical Intelligence",
                   page_icon="🩺", layout="wide")

INK, ACCENT, GOLD, GOOD, WARN, LINE = "#1a2230", "#1f5f6b", "#9a6b1f", "#2f6b45", "#8a5a12", "#dddcd5"

st.markdown(f"""
<style>
  .stApp {{ background: #f6f5f2; }}
  h1, h2, h3 {{ color: {INK}; letter-spacing: -.01em; }}
  .badge {{ display:inline-block; font-family:ui-monospace,monospace; font-size:.68rem;
           letter-spacing:.1em; text-transform:uppercase; padding:.15rem .55rem;
           border-radius:100px; border:1px solid {LINE}; margin-right:.4rem; }}
  .allow {{ color:{GOOD}; border-color:{GOOD}; }}
  .warn  {{ color:{WARN}; border-color:{WARN}; }}
  .block {{ color:#a12f2f; border-color:#a12f2f; }}
  .cite {{ font-family:ui-monospace,monospace; font-size:.72rem; color:{ACCENT}; }}
  .card {{ background:#fff; border:1px solid {LINE}; border-top:3px solid {ACCENT};
          border-radius:4px; padding:1rem 1.2rem; margin-bottom:.6rem; }}
  .human {{ border-left:3px solid {GOLD}; background:#fff; padding:.6rem .9rem;
           border-radius:0 4px 4px 0; margin-bottom:.4rem; font-size:.9rem; }}
  [data-testid="stMetricValue"] {{ color:{ACCENT}; }}
</style>
""", unsafe_allow_html=True)


def build():
    # Built fresh each run: the corpus is tiny, and this avoids Streamlit's
    # cache_resource holding a stale instance across a redeploy (old class → no .mode).
    # It also keeps the governance queue deterministic (resets per interaction).
    claims = pd.read_csv(CLAIMS)
    g = Guardrail()  # shared governance layer
    payer = PayerIntelligenceAgent(guardrail=g).ingest_versions(
        POLICIES / "prior_authorization_v1.md", POLICIES / "prior_authorization_v2.md")
    clinical = ClinicalGrowthAgent(claims, guardrail=g)
    return claims, g, payer, clinical


def badge(decision: str) -> str:
    return f'<span class="badge {decision}">{decision}</span>'


claims, guardrail, payer, clinical = build()

st.title("Payer & Clinical Intelligence")
st.caption("Two governed agents over one auditable layer · demo-scale, production-shaped · "
           "every consequential action is a human-approved proposal")

with st.sidebar:
    st.markdown("### Synthesis mode")
    mode = getattr(payer.retriever, "mode", "extractive")
    if mode == "langchain-llm":
        st.success("🟢 LangChain + LLM — answers are LLM-phrased from retrieved passages.")
    else:
        st.info("⚪ Extractive (offline) — answers are the retrieved passage verbatim.")
    note = getattr(payer.retriever.synthesizer, "fallback_reason", "")
    if note:
        st.caption(f"⚠ {note}")
    st.caption("Enable the LLM path:\n\n"
               "```bash\npip install -r requirements-llm.txt\nexport PCA_LLM=1\nexport OPENAI_API_KEY=sk-...\n```\n"
               "Retrieval + abstention run **before** the LLM, so it only rewords grounded "
               "context — it never invents policy. The citation + abstention contract holds "
               "in both modes.")

tab_p, tab_c, tab_g = st.tabs(["🏛  Payer Intelligence", "🩺  Clinical & Growth", "🛡  Governance"])

# ============================ PAYER =========================================
with tab_p:
    changes = payer.what_changed()
    findings = payer.assess_impact_of_changes(claims)
    total_risk = sum(f.dollars_at_risk for f in findings)

    c1, c2, c3 = st.columns(3)
    c1.metric("Policy sections changed", len(changes))
    c2.metric("Dollars at risk", f"${total_risk:,.0f}")
    c3.metric("Actions awaiting approval", len(guardrail.queue.pending()))

    st.subheader("What changed  ·  v1.0 → v2.0")
    for ch in changes:
        with st.container():
            st.markdown(f'<div class="card"><b>{ch.section}</b> '
                        f'<span class="badge warn">{ch.status}</span><br>'
                        + (f'<span style="color:#a12f2f">− {" ".join(ch.removed_sentences)}</span><br>'
                           if ch.removed_sentences else "")
                        + (f'<span style="color:{GOOD}">+ {" ".join(ch.added_sentences)}</span>'
                           if ch.added_sentences else "")
                        + '</div>', unsafe_allow_html=True)

    st.subheader("Ask the policy  ·  grounded, cited, abstains when uncovered")
    q = st.text_input("Question", "Do MRI scans need prior authorization now?")
    if q:
        ans, verdict = payer.ask(q)
        st.markdown(badge(verdict.decision), unsafe_allow_html=True)
        if ans.abstained:
            st.warning("Not covered by the current policy documents. (abstained)")
        else:
            st.success(ans.text)
            st.markdown(f'<span class="cite">cite: {ans.citations[0]} · confidence {ans.confidence} '
                        f'· mode: {ans.mode}</span>', unsafe_allow_html=True)
        if ans.note:
            st.caption(f"⚠ {ans.note}")

    st.subheader("Operational impact  ·  dollar-ranked priority queue")
    if findings:
        rows = [{"Change": f.change.section,
                 "Rule": f.impact[0].rule,
                 "Claims": f.impact[0].affected_claims,
                 "Dollars at risk": f.dollars_at_risk,
                 "Examples": ", ".join(f.impact[0].example_claim_ids)} for f in findings]
        df = pd.DataFrame(rows)
        fig = go.Figure(go.Bar(
            x=df["Dollars at risk"], y=df["Change"], orientation="h",
            marker_color=ACCENT, text=[f"${v:,.0f}" for v in df["Dollars at risk"]],
            textposition="outside"))
        fig.update_layout(height=240, margin=dict(l=10, r=40, t=10, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          yaxis=dict(autorange="reversed"), xaxis_title="dollars at risk")
        st.plotly_chart(fig, width='stretch')
        st.dataframe(df, width='stretch', hide_index=True)

# ============================ CLINICAL ======================================
with tab_c:
    st.subheader("Cohort identification  ·  member-months, not headcounts")
    labels = {"Depressive disorders (F3*)": "F3", "Anxiety disorders (F4*)": "F4",
              "Back / musculoskeletal (M*)": "M"}
    pick = st.selectbox("Cohort", list(labels))
    coh = clinical.cohort(labels[pick], label=pick)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Members", coh.n_members)
    c2.metric("Member-months", f"{coh.member_months:.0f}")
    c3.metric("Claims", coh.claims)
    c4.metric("BH follow-up rate", f"{clinical.followup_rate(coh):.0%}")

    st.subheader("Service-line growth  ·  by dollars")
    growth = clinical.service_line_growth()
    gdf = pd.DataFrame([{"Service line": g.service_line, "Claims": g.claims,
                         "Dollars": g.dollars, "Util /1k-mm": g.utilization_per_1000_mm}
                        for g in growth])
    fig = go.Figure(go.Bar(x=gdf["Dollars"], y=gdf["Service line"], orientation="h",
                           marker_color=ACCENT, text=[f"${v:,.0f}" for v in gdf["Dollars"]],
                           textposition="outside"))
    fig.update_layout(height=280, margin=dict(l=10, r=50, t=10, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      yaxis=dict(autorange="reversed"), xaxis_title="dollars")
    st.plotly_chart(fig, width='stretch')
    st.dataframe(gdf, width='stretch', hide_index=True)

    top, verdict = clinical.recommend_growth_opportunity()
    st.markdown(f'<div class="human">💡 <b>Opportunity</b> — invest in '
                f'<b>{top.service_line}</b> (${top.dollars:,.0f}) '
                f'{badge(verdict.decision)} → routed to human</div>', unsafe_allow_html=True)

# ============================ GOVERNANCE ====================================
with tab_g:
    st.subheader("Human-decides queue")
    pending = guardrail.queue.pending()
    st.caption(f"{len(pending)} consequential action(s) awaiting approval — nothing auto-executes.")
    for ev in pending:
        st.markdown(f'<div class="human">☐ <b>[{ev.agent}]</b> {ev.action} '
                    f'{badge(ev.decision)}</div>', unsafe_allow_html=True)

    st.subheader("Evidence log")
    st.caption("Every read and action is recorded with its decision, confidence, and citations.")
    log = pd.DataFrame([{"time": e.timestamp.split("T")[-1], "agent": e.agent,
                         "action": e.action, "kind": e.kind.value, "decision": e.decision,
                         "confidence": e.confidence, "human": "yes" if e.needs_human else "—"}
                        for e in guardrail.log])
    st.dataframe(log, width='stretch', hide_index=True)

st.divider()
st.caption("Retriever = TF-IDF (swaps 1:1 for Pinecone + embeddings) · answers extractive-grounded "
           "(plug an LLM, keep the citation + abstention contract) · policies authored, claims synthetic.")
