"""
api/main.py
===========
FastAPI backend exposing the LangGraph support agent as a REST API.

Endpoints:
  POST /chat          — single-turn conversation
  POST /session/start — create a new session (loads long-term memory)
  GET  /health        — health check
  GET  /metrics       — live metrics snapshot

Run:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from loguru import logger

app = FastAPI(
    title="NovaMart AI Support Agent",
    description="LangGraph-powered e-commerce support agent with RAG, memory, and guardrails.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message:     str
    session_id:  Optional[str] = None
    customer_id: Optional[str] = None

class ChatResponse(BaseModel):
    response:      str
    session_id:    str
    intent:        Optional[str]
    escalated:     bool
    latency_ms:    float
    retrieval_type: Optional[str]
    policy_compliant: Optional[bool]
    guardrail_triggered: bool

class SessionStartRequest(BaseModel):
    customer_id: Optional[str] = None

class SessionStartResponse(BaseModel):
    session_id:       str
    customer_context: Optional[str]


# ── In-memory metrics store ───────────────────────────────────────────────────
_metrics = {
    "total_requests":       0,
    "escalations":          0,
    "guardrail_blocks":     0,
    "policy_violations":    0,
    "latencies_ms":         [],
    "intents":              {},
}


@app.get("/health")
def health():
    return {"status": "ok", "service": "NovaMart AI Support Agent"}


@app.post("/session/start", response_model=SessionStartResponse)
def start_session(req: SessionStartRequest):
    """Create a new session and optionally load long-term customer memory."""
    session_id = str(uuid.uuid4())[:12]

    customer_context = None
    if req.customer_id:
        try:
            from graph.memory import get_memory_store
            store = get_memory_store()
            store.upsert_customer(req.customer_id)
            customer_context = store.profile_as_context_string(req.customer_id)
        except Exception as e:
            logger.warning(f"Could not load customer memory: {e}")

    return SessionStartResponse(session_id=session_id, customer_context=customer_context)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Process a single customer message through the LangGraph agent.
    """
    from graph.builder import get_app, run_turn

    session_id = req.session_id or str(uuid.uuid4())[:12]

    try:
        result = run_turn(
            app=get_app(),
            message=req.message,
            session_id=session_id,
            customer_id=req.customer_id,
        )
    except Exception as e:
        logger.error(f"Agent error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    # Update metrics
    _metrics["total_requests"] += 1
    _metrics["latencies_ms"].append(result["latency_ms"])
    if result.get("escalated"):
        _metrics["escalations"] += 1
    guard = result.get("guardrail_result", {})
    if guard and not guard.get("passed", True):
        _metrics["guardrail_blocks"] += 1
    if result.get("policy_compliant") is False:
        _metrics["policy_violations"] += 1
    intent = result.get("intent")
    if intent:
        _metrics["intents"][intent] = _metrics["intents"].get(intent, 0) + 1

    return ChatResponse(
        response=result["response"],
        session_id=session_id,
        intent=result.get("intent"),
        escalated=result.get("escalated", False),
        latency_ms=result.get("latency_ms", 0),
        retrieval_type=result.get("retrieval_type"),
        policy_compliant=result.get("policy_compliant"),
        guardrail_triggered=(guard is not None and not guard.get("passed", True)),
    )


@app.get("/metrics")
def get_metrics():
    """Return live aggregate metrics."""
    lats = _metrics["latencies_ms"]
    if lats:
        import statistics
        lats_sorted = sorted(lats)
        p50 = statistics.median(lats)
        p95 = lats_sorted[int(len(lats_sorted) * 0.95)]
        avg = statistics.mean(lats)
    else:
        p50 = p95 = avg = 0

    total = _metrics["total_requests"]
    return {
        "total_requests":       total,
        "escalation_rate":      _metrics["escalations"] / total if total else 0,
        "guardrail_block_rate": _metrics["guardrail_blocks"] / total if total else 0,
        "policy_violation_rate": _metrics["policy_violations"] / total if total else 0,
        "latency_p50_ms":       p50,
        "latency_p95_ms":       p95,
        "latency_avg_ms":       avg,
        "intent_distribution":  _metrics["intents"],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
        reload=True,
    )
