"""
agents/state.py
===============
Defines the shared state TypedDict that flows through every LangGraph node.

Design: We reuse the supervisor-based state pattern from Lab 8 (university
advising graph), but expand it with all the fields needed for a production
e-commerce support system.

Key design decision: we use add_messages from langgraph.graph.message to
accumulate the conversation history rather than replacing it. This is the
standard LangGraph pattern for maintaining short-term conversational memory.

Every agent reads from and writes to this single state object.
The supervisor uses the 'route_to' field to decide the next node.
The 'guardrail_result' field lets the guardrail layer short-circuit routing.
"""

from typing import TypedDict, Annotated, List, Optional, Dict, Any
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class SupportState(TypedDict):
    # ── Conversation history (auto-accumulated by add_messages) ──────────────
    messages: Annotated[List[BaseMessage], add_messages]

    # ── Customer identity (populated from long-term memory on session start) ─
    customer_id:   Optional[str]      # e.g. "CUST-123456"
    customer_name: Optional[str]      # displayed in responses

    # ── Routing ──────────────────────────────────────────────────────────────
    route_to:       Optional[str]     # "order_agent" | "policy_agent" | "faq_agent" | "escalation_agent" | "END"
    intent:         Optional[str]     # classified intent label from supervisor
    current_stage:  str               # tracks workflow progress (mirrors Lab 8 pattern)

    # ── Guardrails ────────────────────────────────────────────────────────────
    guardrail_result: Optional[Dict[str, Any]]
    # e.g. {"passed": False, "type": "injection", "blocked_message": "..."}

    # ── Agent outputs (each agent writes its result here) ────────────────────
    order_result:   Optional[str]     # order lookup agent response
    policy_result:  Optional[str]     # policy & returns agent response
    faq_result:     Optional[str]     # FAQ / product agent response
    escalation_result: Optional[str]  # escalation summary

    # ── RAG metadata (stored for RAGAS evaluation) ───────────────────────────
    retrieved_chunks:   Optional[List[Dict]]   # the actual chunks retrieved
    retrieval_type:     Optional[str]          # "naive" | "advanced" | "none"

    # ── Final response ────────────────────────────────────────────────────────
    final_response: Optional[str]     # the response sent back to the user

    # ── Evaluation metadata ───────────────────────────────────────────────────
    latency_ms:       Optional[float]   # end-to-end latency
    escalated:        bool              # True if escalation agent was invoked
    policy_compliant: Optional[bool]    # set by LLM-as-judge evaluator
