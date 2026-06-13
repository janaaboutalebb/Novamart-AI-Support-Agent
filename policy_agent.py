"""
agents/policy_agent.py
======================
Policy & Returns Agent — retrieves and interprets return/refund eligibility.

Uses the advanced RAG chain with metadata_filter={"doc_type": "policy"} to
focus retrieval on policy documents only, reducing noise from product catalog chunks.

Also uses the order tools to verify eligibility before making any commitments,
and enforces the policy guardrail: no refund promises above $100 without escalation.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq as ChatOpenAI
from langchain_core.messages import SystemMessage
from loguru import logger

from agents.state import SupportState
from tools.order_tools import check_return_eligibility, lookup_order_by_id

LLM_MODEL      = os.getenv("LLM_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MAX_AUTO_REFUND = float(os.getenv("MAX_REFUND_AMOUNT", "100.0"))

POLICY_SYSTEM_PROMPT = f"""You are NovaMart's Returns & Policy specialist.
Your job is to help customers understand return eligibility, refund timelines, and policies.

Key constraints you MUST follow:
1. NEVER promise a refund exceeding ${MAX_AUTO_REFUND:.0f} without saying escalation is needed.
2. Always check return eligibility before confirming a return can be processed.
3. Always quote the relevant policy section when explaining decisions.
4. If a return is ineligible, explain why clearly and offer alternatives (exchange, warranty claim).
5. Be empathetic — customers contacting about returns are often frustrated."""


def policy_agent_node(state: SupportState) -> SupportState:
    """
    Handles returns, refunds, and policy questions using advanced RAG.
    """
    logger.info("[PolicyAgent] Processing policy/returns query")

    # Get latest human message
    messages = state.get("messages", [])
    latest_message = ""
    for msg in reversed(messages):
        if hasattr(msg, "type") and msg.type == "human":
            latest_message = msg.content
            break

    # Step 1: Try to extract order ID from message for eligibility check
    order_eligibility_info = ""
    import re
    order_id_match = re.search(r'NM-\d{6}-\d{5}', latest_message, re.IGNORECASE)
    if order_id_match:
        order_id = order_id_match.group(0).upper()
        eligibility = check_return_eligibility.invoke({"order_id": order_id})
        order_eligibility_info = f"\n\nReturn Eligibility Check:\n{eligibility}"
        logger.debug(f"[PolicyAgent] Eligibility for {order_id}: {eligibility[:80]}")

    # Step 2: Retrieve relevant policy context using advanced RAG
    from rag.rag_chain import get_advanced_chain
    rag_chain = get_advanced_chain()
    rag_result = rag_chain(
        question=latest_message,
        metadata_filter={"doc_type": "policy"},
    )

    context   = "\n\n---\n\n".join(c["text"] for c in rag_result["context_chunks"])
    chunks    = rag_result["context_chunks"]

    # Step 3: Generate policy-grounded response
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0, )

    prompt = f"""{POLICY_SYSTEM_PROMPT}

Retrieved NovaMart Policy Context:
{context}
{order_eligibility_info}

Customer Question: {latest_message}

Provide a clear, policy-grounded response. If a refund above ${MAX_AUTO_REFUND:.0f} is being
requested, state that this requires supervisor review and will be handled within 1 business day."""

    response = llm.invoke(prompt)
    final_response = response.content

    # Check if escalation is needed (high refund amounts detected in message)
    escalate = False
    if any(kw in latest_message.lower() for kw in ["escalate", "manager", "human", "unacceptable"]):
        escalate = True
    # Rough refund amount extraction
    amount_match = re.search(r'\$(\d+(?:\.\d+)?)', latest_message)
    if amount_match and float(amount_match.group(1)) > MAX_AUTO_REFUND:
        escalate = True
        final_response += f"\n\n⚠️ This refund amount requires supervisor review. I'm escalating this to our team."

    logger.info(f"[PolicyAgent] Done. Escalate={escalate}")

    new_state = {
        **state,
        "policy_result":   final_response,
        "final_response":  final_response,
        "retrieved_chunks": chunks,
        "retrieval_type":  "advanced",
        "current_stage":   "policy_done",
        "escalated":       escalate,
    }
    if escalate:
        new_state["route_to"] = "escalation_agent"
    return new_state
