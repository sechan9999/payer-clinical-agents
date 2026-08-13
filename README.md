# Payer & Clinical Intelligence Agents

Two governed AI agents over one shared, auditable layer — a runnable **demo-scale, production-shaped** prototype of the platform proposal.

> Every consequential action is a **proposal a human approves**. Answers are **grounded with citations** and **abstain** when the documents don't cover the question.

## The two agents

| Agent | Does | Key moves |
|-------|------|-----------|
| **Payer Intelligence** | Monitors payer-policy changes, assesses operational impact, prioritizes actions | Versioned ingestion → **diff (what changed)** → grounded read w/ citations → rule-based impact → dollar-ranked queue |
| **Clinical & Growth** | Cohort identification, quality insight, service-line growth | Cohort in **member-months** → QI metric → utilization/cost trend → opportunity flag |

## Shared layer

- **RAG** — parse → chunk-with-overlap → embed → retrieve top-k, **cite source + section**, **abstain** below a confidence floor. (`src/rag/`)
- **Rules + classifier** — auditable operational-impact scoring, not the LLM. (`src/impact/`)
- **Governance** — allow / warn / block decision table, evidence log, **human-decides queue**. (`src/governance/`)

## Run it

```bash
pip install -r requirements.txt
python demo.py          # end-to-end walkthrough of both agents
python tests/test_agents.py   # or: pytest tests/
streamlit run app.py    # dashboard
```

## Optional: LangChain + LLM synthesis

The demo answers **extractively** by default (offline, no key). To have an LLM phrase
the answer from the retrieved passages instead:

```bash
pip install -r requirements-llm.txt
export PCA_LLM=1
export OPENAI_API_KEY=sk-...
export PCA_LLM_MODEL=gpt-4o-mini   # optional
```

Retrieval and **abstention run before** the LLM, so the model only rewords grounded
context — it never invents policy, and the **citation + abstention contract holds in
both modes**. If the package or key is missing, it **falls back to extractive** with a
visible note (see `src/rag/synthesis.py`). Wiring: LangChain LCEL chain
`prompt | ChatOpenAI | StrOutputParser`.

## Honesty

- Retriever uses **TF-IDF** so the demo runs offline; the interface swaps 1:1 for real embeddings + Pinecone (`Retriever` / `Embedder` protocols).
- LLM synthesis defaults to **extractive** (returns the cited source text), so answers are grounded and reproducible with no API key. Plug an LLM into `answer()` for fluent synthesis — the citation + abstention contract stays.
- Policy documents in `data/policies/` are **authored samples**, written to exercise the pipeline cleanly. Claims in `data/claims_demo.csv` are **synthetic**.
- The architecture is production-shaped; a real deployment's first 90 days hardens ingestion, evaluation, and access control against live feeds.

## Layout

```
data/policies/       versioned sample payer policies (v1, v2)
data/claims_demo.csv synthetic claims for cohort + impact
src/rag/             ingest, retriever (cite/abstain), version diff
src/impact/          rule engine + impact scoring
src/governance/      guardrails, evidence log, human-decides queue
src/agents/          payer_agent, clinical_agent, base
demo.py              runnable end-to-end
tests/               unit tests
```
