"""
agents/escalation_agent.py
===========================
Escalation Agent — handles complaints, high-severity issues, and explicit escalation requests.

Produces a structured handoff summary for human agents, including:
- Customer ID and name
- Issue classification and severity
- Conversation summary
- Recommended action
- Relevant policy sections

Also detects high-severity toxicity and routes appropriately with de-escalation language.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq as ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from loguru import logger

from agents.state import SupportState

LLM_MODEL      = os.getenv("LLM_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

ESCALATION_SYSTEM_PROMPT = """You are NovaMart's Escalation Specialist.
When a customer issue cannot be resolved by automated support, you:
1. Acknowledge their frustration empathetically and professionally.
2. Assure them their case is being escalated to a human specialist.
3. Provide a case reference number (use a generated ID).
4. Set clear expectations for next steps and resolution timeline.

NEVER:
- Dismiss or minimize the customer's frustration
- Make promises about refund amounts above $100 without noting supervisor approval is needed
- Use scripted-sounding apologies — be genuinely empathetic

You will also generate a structured handoff summary for the human agent team."""

HANDOFF_PROMPT = """Generate a structured handoff summary for the human agent team.

Conversation history:
{history}

Customer message: {message}

Format EXACTLY as:
===== HANDOFF SUMMARY =====
Case ID: [generate a unique ID like ESC-YYYYMMDD-XXXX]
Priority: [LOW / MEDIUM / HIGH / URGENT]
Issue Type: [returns/refund | order issue | product complaint | policy dispute | other]
Customer Sentiment: [frustrated | neutral | hostile | distressed]
Issue Summary: [2-3 sentences describing the core problem]
Actions Taken So Far: [what automated system already checked/told the customer]
Recommended Next Steps: [specific actions for the human agent]
Relevant Policy: [cite the applicable policy section]
================================"""


def escalation_agent_node(state: SupportState) -> SupportState:
    """
    Generates both a customer-facing empathetic response and a structured handoff summary.
    """
    logger.info("[EscalationAgent] Handling escalation")

    messages = state.get("messages", [])
    latest_message = ""
    history_lines  = []

    for msg in messages:
        if hasattr(msg, "type"):
            role = "Customer" if msg.type == "human" else "Support"
            history_lines.append(f"{role}: {msg.content[:200]}")
            if msg.type == "human":
                latest_message = msg.content
        elif isinstance(msg, dict):
            role = "Customer" if msg.get("role") == "user" else "Support"
            history_lines.append(f"{role}: {msg.get('content','')[:200]}")

    history_text = "\n".join(history_lines[-10:])  # last 10 turns

    llm = ChatOpenAI(model=LLM_MODEL, temperature=0.3,)

    # Step 1: Customer-facing empathetic response
    customer_prompt = f"""{ESCALATION_SYSTEM_PROMPT}

Previous conversation context:
{history_text}

Latest customer message: {latest_message}

Write a warm, empathetic response that acknowledges the issue and explains
that a human specialist will follow up within 4-24 hours."""

    customer_response = llm.invoke(customer_prompt).content

    # Step 2: Internal handoff summary for human agents
    handoff_summary = llm.invoke(
        HANDOFF_PROMPT.format(history=history_text, message=latest_message)
    ).content

    logger.info("[EscalationAgent] Escalation handled. Handoff summary generated.")
    logger.debug(f"Handoff:\n{handoff_summary}")

    # Final response combines both (in production, handoff goes to internal ticketing system)
    final_response = customer_response
    full_output    = f"{customer_response}\n\n[INTERNAL]\n{handoff_summary}"

    return {
        **state,
        "escalation_result": full_output,
        "final_response":    final_response,
        "escalated":         True,
        "current_stage":     "escalation_done",
        "route_to":          "END",
    }
