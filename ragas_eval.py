"""
evaluation/ragas_eval.py
========================
Runs RAGAS evaluation comparing naive (baseline) vs advanced RAG pipelines.

Metrics computed:
  - context_precision  : Are the retrieved chunks relevant to the question?
  - context_recall     : Do the retrieved chunks contain the ground truth answer?
  - faithfulness       : Is the generated answer grounded in the retrieved context?
  - answer_relevancy   : Is the answer relevant to the question?

Also tracks latency per retrieval method.

Run:
    python evaluation/ragas_eval.py

Output:
    evaluation/ragas_results.json   — full per-question results
    evaluation/ragas_summary.json   — aggregated comparison table
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from loguru import logger

RESULTS_PATH = Path(__file__).parent / "ragas_results.json"
SUMMARY_PATH = Path(__file__).parent / "ragas_summary.json"

# RAG evaluation questions with ground truth answers (used for context_recall)
EVAL_QUESTIONS = [
    {
        "question": "What is the return window for NovaMart products?",
        "ground_truth": "Most items may be returned within 30 days of the delivery date for a full refund or exchange.",
        "filter": {"doc_type": "policy"},
    },
    {
        "question": "How long does standard shipping take?",
        "ground_truth": "Standard shipping takes 5–7 business days from the ship date.",
        "filter": {"doc_type": "faq"},
    },
    {
        "question": "What happens if my package is lost?",
        "ground_truth": "If your tracking shows 'delivered' but you have not received the package, check with neighbors and in common areas. Wait 24 hours. If unresolved after 48 hours, contact NovaMart Support. NovaMart will reship or refund verified lost packages.",
        "filter": {"doc_type": "policy"},
    },
    {
        "question": "What is the battery life of the NovaMart Wireless Earbuds Pro?",
        "ground_truth": "The earbuds provide up to 8 hours of playback per charge. The charging case provides an additional 24 hours, giving 32 hours total.",
        "filter": {"doc_type": "faq"},
    },
    {
        "question": "Can I return earbuds that I have already opened?",
        "ground_truth": "Hygiene products that have been opened (earbuds, headphones without original seal) are non-returnable.",
        "filter": {"doc_type": "policy"},
    },
    {
        "question": "What is the refund threshold that requires supervisor approval?",
        "ground_truth": "Refunds up to $100 are approved automatically. Refunds between $100 and $500 require supervisor review. Refunds above $500 require senior management approval.",
        "filter": {"doc_type": "policy"},
    },
    {
        "question": "Is the ErgoPeak Standing Desk motorized?",
        "ground_truth": "Yes. The ErgoPeak Standing Desk has a dual-motor electric lift system with height range 24\"–50\". It includes three programmable memory presets.",
        "filter": {"doc_type": "catalog"},
    },
    {
        "question": "What payment methods does NovaMart accept?",
        "ground_truth": "NovaMart accepts Visa, Mastercard, American Express, Discover, PayPal, Apple Pay, Google Pay, and NovaMart store credit.",
        "filter": {"doc_type": "faq"},
    },
    {
        "question": "What is NovaMart's warranty period?",
        "ground_truth": "NovaMart warrants products for one year from the original date of purchase, covering material defects in workmanship and materials under normal use.",
        "filter": {"doc_type": "policy"},
    },
    {
        "question": "Does NovaMart offer price matching?",
        "ground_truth": "Yes. NovaMart matches prices found at Amazon, Best Buy, or Target within 14 days of purchase for identical items. Exclusions apply for clearance and third-party sellers.",
        "filter": {"doc_type": "faq"},
    },
]


def run_retrieval_eval(use_advanced: bool) -> List[Dict[str, Any]]:
    """Run RAGAS evaluation on a set of questions using the specified retriever."""
    from ragas import evaluate
    from ragas.metrics import (
        context_precision,
        context_recall,
        faithfulness,
        answer_relevancy,
    )
    from datasets import Dataset
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    retriever_type = "advanced" if use_advanced else "naive"
    logger.info(f"Running RAGAS evaluation: {retriever_type} retriever")

    if use_advanced:
        from rag.advanced_retriever import AdvancedRetriever
        retriever = AdvancedRetriever()
    else:
        from rag.naive_retriever import NaiveRetriever
        retriever = NaiveRetriever()

    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    llm = ChatOpenAI(model=os.getenv("LLM_MODEL", "gpt-4o-mini"), temperature=0)

    ANSWER_PROMPT = ChatPromptTemplate.from_messages([
        ("system", "Answer the question using only the provided context. Be concise."),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ])
    answer_chain = ANSWER_PROMPT | llm | StrOutputParser()

    rows = []
    latencies = []

    for item in EVAL_QUESTIONS:
        q       = item["question"]
        gt      = item["ground_truth"]
        filt    = item.get("filter") if use_advanced else None

        t0 = time.time()
        if use_advanced:
            chunks = retriever.retrieve(q, metadata_filter=filt)
        else:
            chunks = retriever.retrieve(q)
        latency_ms = (time.time() - t0) * 1000
        latencies.append(latency_ms)

        contexts = [c["text"] for c in chunks]
        context_str = "\n\n---\n\n".join(contexts)
        answer = answer_chain.invoke({"context": context_str, "question": q})

        rows.append({
            "question":   q,
            "answer":     answer,
            "contexts":   contexts,
            "ground_truth": gt,
            "latency_ms": latency_ms,
        })

    # Build HuggingFace Dataset for RAGAS
    dataset = Dataset.from_list(rows)

    openai_key = os.getenv("OPENAI_API_KEY")
    llm_ragas  = ChatOpenAI(model="gpt-4o-mini", openai_api_key=openai_key)
    emb_ragas  = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=openai_key)

    result = evaluate(
        dataset,
        metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
        llm=llm_ragas,
        embeddings=emb_ragas,
    )

    df = result.to_pandas()

    # Attach latency
    df["latency_ms"] = [r["latency_ms"] for r in rows]
    df["retriever"]  = retriever_type

    return df.to_dict(orient="records"), {
        "retriever":         retriever_type,
        "context_precision": float(df["context_precision"].mean()),
        "context_recall":    float(df["context_recall"].mean()),
        "faithfulness":      float(df["faithfulness"].mean()),
        "answer_relevancy":  float(df["answer_relevancy"].mean()),
        "avg_latency_ms":    float(df["latency_ms"].mean()),
        "p95_latency_ms":    float(df["latency_ms"].quantile(0.95)),
    }


def main():
    logger.info("Starting RAGAS evaluation — baseline vs advanced")

    naive_rows,    naive_summary    = run_retrieval_eval(use_advanced=False)
    advanced_rows, advanced_summary = run_retrieval_eval(use_advanced=True)

    all_rows = naive_rows + advanced_rows

    # Save per-question results
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_rows, f, indent=2, default=str)

    # Save summary comparison
    comparison = {
        "naive":    naive_summary,
        "advanced": advanced_summary,
        "improvements": {
            "context_precision": advanced_summary["context_precision"] - naive_summary["context_precision"],
            "context_recall":    advanced_summary["context_recall"]    - naive_summary["context_recall"],
            "faithfulness":      advanced_summary["faithfulness"]      - naive_summary["faithfulness"],
            "answer_relevancy":  advanced_summary["answer_relevancy"]  - naive_summary["answer_relevancy"],
            "latency_delta_ms":  advanced_summary["avg_latency_ms"]    - naive_summary["avg_latency_ms"],
        },
    }

    with open(SUMMARY_PATH, "w") as f:
        json.dump(comparison, f, indent=2)

    logger.success(f"RAGAS results saved → {RESULTS_PATH}")
    logger.success(f"RAGAS summary saved → {SUMMARY_PATH}")

    # Print comparison table
    print("\n" + "="*60)
    print("RAGAS Evaluation: Naive vs Advanced RAG")
    print("="*60)
    print(f"{'Metric':<25} {'Naive':>10} {'Advanced':>10} {'Delta':>10}")
    print("-"*60)
    for metric in ["context_precision", "context_recall", "faithfulness", "answer_relevancy"]:
        n = naive_summary[metric]
        a = advanced_summary[metric]
        d = comparison["improvements"][metric]
        sign = "+" if d >= 0 else ""
        print(f"{metric:<25} {n:>10.3f} {a:>10.3f} {sign+f'{d:.3f}':>10}")
    print(f"{'avg_latency_ms':<25} {naive_summary['avg_latency_ms']:>10.1f} {advanced_summary['avg_latency_ms']:>10.1f}")
    print("="*60)


if __name__ == "__main__":
    main()
