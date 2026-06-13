"""
agents/supervisor.py
====================
Supervisor / Router agent — the entry point for every customer message.

Reuses the stage-based routing pattern from Lab 8 (university advising graph)
but classifies intent using an LLM rather than hardcoded stage transitions.

Routing logic:
  ORDER_QUERY      → order_agent    (track, status, tracking number, cancellation)
  RETURN_REFUND    → policy_agent   (return eligibility, refund process, exchange)
  PRODUCT_FAQ      → faq_agent      (product specs, compatibility, shipping time, policy)
  COMPLAINT        → escalation_agent if high severity, else policy_agent
  ESCALATION       → escalation_agent
  GENERAL_CHAT     → faq_agent      (catch-all)
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq as ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage
from loguru import logger

from agents.state import SupportState

LLM_MODEL      = os.getenv("LLM_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

llm = ChatOpenAI(model=LLM_MODEL, temperature=0, )

# ── Intent classification prompt ──────────────────────────────────────────────
INTENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are the routing supervisor for NovaMart customer support.
Classify the customer's latest message into exactly ONE of these intents:

ORDER_QUERY     - tracking order, order status, where is my package, cancellation status
RETURN_REFUND   - return, refund, exchange, money back, return label, return shipping
PRODUCT_FAQ     - product question, specs, features, compatibility, how-to, price, availability
COMPLAINT       - angry message, poor experience, broken item, wrong item, very frustrated
ESCALATION      - explicitly asks for human, manager, escalate, not resolved, unacceptable
GENERAL_CHAT    - greeting, thank you, unrelated question, unclear intent

Reply with ONLY the intent label. No explanation."""),
    ("human", "Customer message: {message}"),
])

ROUTE_MAP = {
    "ORDER_QUERY":  "order_agent",
    "RETURN_REFUND": "policy_agent",
    "PRODUCT_FAQ":  "faq_agent",
    "COMPLAINT":    "escalation_agent",
    "ESCALATION":   "escalation_agent",
    "GENERAL_CHAT": "faq_agent",
}


def supervisor_node(state: SupportState) -> SupportState:
    """
    Reads the latest human message, classifies intent, sets route_to and current_stage.
    Mirrors the supervisor pattern from Lab 8.
    """
    logger.info("[Supervisor] Classifying intent...")

    # Get the latest human message
    messages = state.get("messages", [])
    latest_human = ""
    for msg in reversed(messages):
        if hasattr(msg, "type") and msg.type == "human":
            latest_human = msg.content
            break
        elif isinstance(msg, dict) and msg.get("role") == "user":
            latest_human = msg.get("content", "")
            break

    if not latest_human:
        return {**state, "route_to": "faq_agent", "intent": "GENERAL_CHAT", "current_stage": "routed"}

    # Check if guardrail already blocked this
    if state.get("guardrail_result") and not state["guardrail_result"].get("passed", True):
        return {**state, "route_to": "END", "current_stage": "blocked"}

    # Classify intent
    chain  = INTENT_PROMPT | llm | StrOutputParser()
    intent = chain.invoke({"message": latest_human}).strip()
    intent = intent if intent in ROUTE_MAP else "GENERAL_CHAT"
    route  = ROUTE_MAP[intent]

    logger.info(f"[Supervisor] Intent: {intent} → Route: {route}")

    return {
        **state,
        "intent":        intent,
        "route_to":      route,
        "current_stage": "routed",
    }


def supervisor_router(state: SupportState) -> str:
    """
    Conditional edge function: reads state['route_to'] and returns the next node name.
    This is the router function passed to add_conditional_edges, as in Lab 8.
    """
    if state.get("guardrail_result") and not state["guardrail_result"].get("passed", True):
        logger.info("[Router] Guardrail blocked — ending")
        return "END"

    route = state.get("route_to", "faq_agent")
    logger.info(f"[Router] Routing to: {route}")
    return route
