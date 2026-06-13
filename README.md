# NovaMart AI Customer Support Agent
### CSAI 422 Capstone Project — Option A: E-Commerce Customer Support

A production-grade AI support system built with **LangGraph**, **LangChain**, and **ChromaDB** featuring multi-agent routing, hybrid RAG, dual-layer memory, and comprehensive guardrails.

---

## Architecture

```
User Message
    ↓
Guardrails Layer        ← injection detection, toxicity filter
    ↓
Supervisor Agent        ← intent classification, routing (LangGraph)
    ↓
┌─────────────────────────────────────────────────────┐
│  Order Agent  │  Policy Agent  │  FAQ Agent  │  Escalation Agent  │
└─────────────────────────────────────────────────────┘
    ↓                                        ↓
Short-term Memory (MemorySaver)     Long-term Memory (SQLite)
    ↓
Response Formatter  ← policy guardrail check
    ↓
Final Response
```

## Rubric Coverage

| Criterion | Implementation |
|-----------|---------------|
| **Advanced RAG (25%)** | Naive baseline + hybrid BM25+dense+reranking advanced pipeline. RAGAS evaluation in `evaluation/ragas_eval.py`. Chunking: `RecursiveCharacterTextSplitter` 512 chars, 64 overlap. Agentic RAG decision in `rag/rag_chain.py`. |
| **Multiagent + Memory (25%)** | 5-node LangGraph graph (guardrails + supervisor + 4 specialists). `MemorySaver` short-term + SQLite long-term. Pattern from Lab 8. |
| **Guardrails (15%)** | 3 classes: `InputGuardrail` (injection), `PolicyGuardrail` (over-commitment), `ToxicityGuardrail` (hostile). Tested on 13 adversarial cases. |
| **Observability & Eval (10%)** | RAGAS metrics, LLM-as-judge, latency P50/P95, resolution rate, routing accuracy. Dashboard in `evaluation/dashboard.py`. |
| **Oral Exam (25%)** | See `ORAL_EXAM_QA.md` for component-level Q&A. |

---

## Quick Start

### 1. Clone and set up environment

```bash
git clone <your-repo-url>
cd ecommerce_support_agent

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Generate data

```bash
python data/generate_orders.py       # Creates data/orders.json (250 orders)
python data/generate_policies.py     # Creates policy/FAQ documents
```

### 4. Ingest documents into ChromaDB

```bash
python rag/ingest.py
```

### 5. Generate test conversations

```bash
python evaluation/synthetic_conversations.py
```

### 6. Run the API

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 7. Run the Streamlit frontend

```bash
streamlit run frontend/app.py
```

### 8. Run evaluations

```bash
# RAGAS evaluation (naive vs advanced RAG)
python evaluation/ragas_eval.py

# Full agent evaluation with LLM-as-judge
python evaluation/llm_judge.py

# Evaluation dashboard
streamlit run evaluation/dashboard.py
```

---

## Project Structure

```
ecommerce_support_agent/
├── README.md
├── requirements.txt
├── .env.example
├── tool_disclosure.md
│
├── data/
│   ├── generate_orders.py          # Faker: 250 synthetic orders
│   ├── generate_policies.py        # Policy/FAQ document writer
│   ├── policies/                   # shipping, returns, warranty
│   └── faq/                        # faq.txt, product_catalog.txt
│
├── rag/
│   ├── ingest.py                   # Chunk → embed → ChromaDB
│   ├── naive_retriever.py          # Baseline: top-k cosine
│   ├── advanced_retriever.py       # Hybrid BM25+dense+reranking
│   └── rag_chain.py                # Agentic RAG chain
│
├── agents/
│   ├── state.py                    # SupportState TypedDict
│   ├── supervisor.py               # Intent classification + routing
│   ├── order_agent.py              # Order lookup (tool-calling)
│   ├── policy_agent.py             # Returns/refunds (RAG)
│   ├── faq_agent.py                # Product FAQ (agentic RAG)
│   └── escalation_agent.py        # Handoff summary
│
├── graph/
│   ├── builder.py                  # StateGraph assembly + run_turn()
│   └── memory.py                   # MemorySaver + SQLite store
│
├── guardrails/
│   └── guardrails.py               # All 3 guardrail classes + nodes
│
├── tools/
│   └── order_tools.py              # @tool order lookup functions
│
├── evaluation/
│   ├── synthetic_conversations.py  # 35 test conversations
│   ├── ragas_eval.py               # RAGAS baseline vs advanced
│   ├── llm_judge.py                # Full system evaluation
│   └── dashboard.py                # Streamlit metrics dashboard
│
├── api/
│   └── main.py                     # FastAPI REST backend
│
└── frontend/
    └── app.py                      # Streamlit chat UI
```

---

## Design Decisions

### Why hybrid search over naive cosine similarity?
Dense-only retrieval misses exact keyword matches (e.g. policy section numbers, SKU codes). BM25 catches these. Reciprocal Rank Fusion merges both ranked lists without requiring score normalization. Combined with FlashRank cross-encoder reranking, context precision improves significantly over the baseline.

### Why SQLite for long-term memory?
Zero configuration, file-based, standard Python. LangGraph's `SqliteSaver` uses it natively. No external service required. Alternatives (Redis, Postgres) add infrastructure complexity without benefit at this scale.

### Why supervisor-back routing (not linear)?
E-commerce conversations can touch multiple domains in one session (order lookup → return eligibility → escalation). A supervisor that can route dynamically handles this naturally. Mirrors the Lab 8 pattern taught in the course.

### Why metadata filtering in advanced RAG?
Pre-filtering by `doc_type` (policy/faq/catalog) before retrieval reduces noise and improves precision without embedding overhead. A policy question should never retrieve catalog chunks.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | required | OpenAI API key |
| `LLM_MODEL` | `gpt-4o-mini` | LLM model name |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHROMA_PERSIST_DIR` | `./data/chroma_db` | ChromaDB storage |
| `MEMORY_DB_PATH` | `./data/memory.db` | SQLite long-term memory |
| `ORDERS_DB_PATH` | `./data/orders.json` | Synthetic orders |
| `MAX_REFUND_AMOUNT` | `100.0` | Policy guardrail threshold |

---

## Team

Group project — CSAI 422 | Newgiza University
