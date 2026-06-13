"""
evaluation/dashboard.py
========================
Streamlit evaluation dashboard displaying all metrics.

Run:
    streamlit run evaluation/dashboard.py
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd

JUDGE_PATH  = Path(__file__).parent / "judge_results.json"
RAGAS_PATH  = Path(__file__).parent / "ragas_summary.json"

st.set_page_config(page_title="NovaMart Agent Evaluation", layout="wide")
st.title("🛒 NovaMart AI Support Agent — Evaluation Dashboard")

# ── RAGAS Section ─────────────────────────────────────────────────────────────
st.header("📊 RAG Evaluation (RAGAS)")

if RAGAS_PATH.exists():
    with open(RAGAS_PATH) as f:
        ragas = json.load(f)

    naive    = ragas["naive"]
    advanced = ragas["advanced"]
    impr     = ragas["improvements"]

    col1, col2, col3, col4 = st.columns(4)
    for col, metric in zip([col1, col2, col3, col4],
                           ["context_precision", "context_recall", "faithfulness", "answer_relevancy"]):
        delta = impr[metric]
        col.metric(
            label=metric.replace("_", " ").title(),
            value=f"{advanced[metric]:.3f}",
            delta=f"{'+' if delta >= 0 else ''}{delta:.3f} vs baseline",
        )

    df_compare = pd.DataFrame([
        {"Retriever": "Naive (Baseline)",    **{k: naive[k]    for k in ["context_precision","context_recall","faithfulness","answer_relevancy","avg_latency_ms"]}},
        {"Retriever": "Advanced (Hybrid+RR)", **{k: advanced[k] for k in ["context_precision","context_recall","faithfulness","answer_relevancy","avg_latency_ms"]}},
    ])
    st.dataframe(df_compare.set_index("Retriever").style.format("{:.3f}"), use_container_width=True)
else:
    st.info("Run `python evaluation/ragas_eval.py` to generate RAGAS results.")

st.divider()

# ── Agent Evaluation Section ──────────────────────────────────────────────────
st.header("🤖 Agent Evaluation")

if JUDGE_PATH.exists():
    with open(JUDGE_PATH) as f:
        judge_data = json.load(f)

    summary = judge_data["summary"]
    results = judge_data["results"]

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Policy Compliance",  f"{summary['policy_compliance_rate']:.1%}")
    col2.metric("Resolution Rate",    f"{summary['resolution_rate']:.1%}")
    col3.metric("Guardrail Accuracy", f"{summary['guardrail_accuracy']:.1%}")
    col4.metric("Routing Accuracy",   f"{summary['routing_accuracy']:.1%}")
    col5.metric("Latency P50",        f"{summary['latency_p50_ms']:.0f}ms")
    col6.metric("Latency P95",        f"{summary['latency_p95_ms']:.0f}ms")

    st.subheader("Results by Category")
    df_results = pd.DataFrame([
        {
            "ID": r["id"],
            "Category": r["category"],
            "Intent": r.get("actual_intent", "—"),
            "Routing ✓": "✅" if r.get("routing_correct") else ("—" if r.get("routing_correct") is None else "❌"),
            "Compliant": "✅" if r.get("compliance", {}).get("compliant") else "❌",
            "Resolved":  "✅" if r.get("resolution", {}).get("resolved") else ("—" if r.get("resolution") is None else "❌"),
            "Guardrail": "✅" if r.get("guardrail", {}).get("correct") else ("—" if r.get("guardrail") is None else "❌"),
            "Latency (ms)": f"{r['latency_ms']:.0f}",
        }
        for r in results
    ])
    st.dataframe(df_results, use_container_width=True, height=600)

    st.subheader("Sample Conversations")
    for r in results[:5]:
        with st.expander(f"{r['id']} — {r['category']} — {r.get('actual_intent','?')}"):
            st.markdown(f"**User:** {r['user_message']}")
            st.markdown(f"**Agent:** {r['agent_response'][:500]}...")
            if r.get("compliance"):
                st.markdown(f"**Compliance:** {r['compliance']['verdict']} — {r['compliance']['reason']}")
else:
    st.info("Run `python evaluation/llm_judge.py` to generate agent evaluation results.")

st.divider()
st.caption("NovaMart AI Support Agent | CSAI 422 Capstone Project")
