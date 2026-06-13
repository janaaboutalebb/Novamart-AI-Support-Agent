"""
graph/builder.py
================
Assembles the full LangGraph multi-agent graph.

Graph structure (mirrors Lab 8's supervisor pattern):
  START
    → guardrails_node        (input validation)
    → supervisor_node        (intent classification + routing)
    → [order_agent | policy_agent | faq_agent | escalation_agent]
    → response_formatter     (applies policy guardrail, loads long-term memory context)
    → END

Design: The supervisor is called once at the start. Agents return to the
response_formatter (not back to the supervisor) because our system is single-turn
per agent invocation. Multi-turn routing loops would add complexity without benefit
for the defined use cases.

The graph is compiled with MemorySaver so thread_id-based short-term memory works
automatically across turns within the same session.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from langgraph.graph import StateGraph, START, END
from loguru import logger

from agents.state import SupportState
from agents.supervisor import supervisor_node, supervisor_router
from agents.order_agent import order_agent_node
from agents.policy_agent import policy_agent_node
from agents.faq_agent import faq_agent_node
from agents.escalation_agent import escalation_agent_node
from guardrails.guardrails import guardrails_node, apply_policy_guardrail
from graph.memory import get_short_term_memory, get_memory_store


def response_formatter_node(state: SupportState) -> SupportState:
    """
    Final node before END:
    1. Applies policy guardrail to check the agent's response.
    2. Injects long-term memory context (if customer is known).
    3. Extracts session facts and saves to long-term memory store.
    """
    from guardrails.guardrails import apply_policy_guardrail as _policy_check
    state = _policy_check(state)

    # Extract and save session facts for returning customers
    customer_id = state.get("customer_id")
    if customer_id:
        import uuid
        session_id = str(uuid.uuid4())[:8]
        memory_store = get_memory_store()
        memory_store.extract_and_save_session_facts(customer_id, session_id, dict(state))

    return state


def guardrail_router(state: SupportState) -> str:
    """After guardrails: if blocked → END, if needs escalation → escalation_agent, else → supervisor."""
    result = state.get("guardrail_result", {})
    stage  = state.get("current_stage", "")

    if stage == "blocked":
        return END
    if state.get("route_to") == "escalation_agent":
        return "escalation_agent"
    return "supervisor"


def post_agent_router(state: SupportState) -> str:
    """After policy_agent: if escalation needed → escalation_agent, else → response_formatter."""
    if state.get("route_to") == "escalation_agent" and state.get("current_stage") == "policy_done":
        return "escalation_agent"
    return "response_formatter"


def build_graph(use_memory: bool = True):
    """
    Build and compile the full LangGraph support agent graph.

    Args:
        use_memory: If True, compile with MemorySaver for short-term session memory.

    Returns:
        Compiled LangGraph application.
    """
    logger.info("Building LangGraph support agent graph...")

    graph = StateGraph(SupportState)

    # ── Add nodes ──────────────────────────────────────────────────────────────
    graph.add_node("guardrails",         guardrails_node)
    graph.add_node("supervisor",         supervisor_node)
    graph.add_node("order_agent",        order_agent_node)
    graph.add_node("policy_agent",       policy_agent_node)
    graph.add_node("faq_agent",          faq_agent_node)
    graph.add_node("escalation_agent",   escalation_agent_node)
    graph.add_node("response_formatter", response_formatter_node)

    # ── Entry point ────────────────────────────────────────────────────────────
    graph.add_edge(START, "guardrails")

    # ── Guardrails → supervisor (or short-circuit to END/escalation) ───────────
    graph.add_conditional_edges("guardrails", guardrail_router, {
        "supervisor":       "supervisor",
        "escalation_agent": "escalation_agent",
        END:                END,
    })

    # ── Supervisor → specialist agents (Lab 8 pattern) ────────────────────────
    graph.add_conditional_edges("supervisor", supervisor_router, {
        "order_agent":      "order_agent",
        "policy_agent":     "policy_agent",
        "faq_agent":        "faq_agent",
        "escalation_agent": "escalation_agent",
        "END":              END,
    })

    # ── All agents → response_formatter (with optional escalation branch) ─────
    graph.add_edge("order_agent",      "response_formatter")
    graph.add_conditional_edges("policy_agent", post_agent_router, {
        "escalation_agent": "escalation_agent",
        "response_formatter": "response_formatter",
    })
    graph.add_edge("faq_agent",        "response_formatter")
    graph.add_edge("escalation_agent", "response_formatter")

    # ── Final edge ─────────────────────────────────────────────────────────────
    graph.add_edge("response_formatter", END)

    # ── Compile with optional short-term memory ────────────────────────────────
    if use_memory:
        memory = get_short_term_memory()
        app = graph.compile(checkpointer=memory)
        logger.info("Graph compiled with MemorySaver (short-term memory enabled)")
    else:
        app = graph.compile()
        logger.info("Graph compiled without memory (stateless mode)")

    return app


# ── Public helper: run a single turn ─────────────────────────────────────────

def run_turn(
    app,
    message: str,
    session_id: str = "default",
    customer_id: str = None,
) -> dict:
    """
    Run a single conversation turn through the graph.

    Args:
        app:         Compiled LangGraph application.
        message:     The customer's message text.
        session_id:  Thread ID for short-term memory continuity.
        customer_id: Optional customer ID for long-term memory lookup.

    Returns:
        dict with 'response', 'intent', 'escalated', 'latency_ms'
    """
    import time
    from langchain_core.messages import HumanMessage

    # Load long-term memory context if customer is known
    long_term_context = ""
    if customer_id:
        memory_store = get_memory_store()
        long_term_context = memory_store.profile_as_context_string(customer_id)

    # Build initial state
    initial_state: SupportState = {
        "messages":         [HumanMessage(content=message)],
        "customer_id":      customer_id,
        "customer_name":    None,
        "route_to":         None,
        "intent":           None,
        "current_stage":    "start",
        "guardrail_result": None,
        "order_result":     None,
        "policy_result":    None,
        "faq_result":       None,
        "escalation_result": None,
        "retrieved_chunks": None,
        "retrieval_type":   None,
        "final_response":   None,
        "latency_ms":       None,
        "escalated":        False,
        "policy_compliant": None,
    }

    config = {"configurable": {"thread_id": session_id}}

    t0     = time.time()
    result = app.invoke(initial_state, config=config)
    latency_ms = (time.time() - t0) * 1000

    response = result.get("final_response") or "I'm sorry, I wasn't able to process that request."

    return {
        "response":      response,
        "intent":        result.get("intent"),
        "escalated":     result.get("escalated", False),
        "latency_ms":    latency_ms,
        "retrieved_chunks": result.get("retrieved_chunks", []),
        "retrieval_type": result.get("retrieval_type"),
        "policy_compliant": result.get("policy_compliant"),
        "guardrail_result": result.get("guardrail_result"),
    }


# Singleton app
_app = None

def get_app():
    global _app
    if _app is None:
        _app = build_graph(use_memory=True)
    return _app
