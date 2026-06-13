"""
agents/order_agent.py
=====================
Order Lookup Agent — handles all order status, tracking, and cancellation queries.

Pattern: LLM + ToolNode (reactive tool calling from Lab 6).
The agent binds the order tools with bind_tools() and loops until all tool
calls are resolved, then formats a final customer-facing response.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq as ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from loguru import logger

from agents.state import SupportState
from tools.order_tools import ORDER_TOOLS

LLM_MODEL      = os.getenv("LLM_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

ORDER_SYSTEM_PROMPT = """You are NovaMart's Order Support specialist.
Your job is to help customers with order tracking, status updates, and related questions.

You have access to tools to look up orders. Use them to get accurate information.
Never guess order statuses — always check with a tool.

Be empathetic but concise. If an order is delayed, acknowledge the inconvenience.
Always provide the tracking number and carrier when available.
If you cannot resolve the issue with available tools, indicate escalation is needed."""


def order_agent_node(state: SupportState) -> SupportState:
    """
    Handles order lookup queries using reactive tool calling (Lab 6 pattern).
    Uses a simple loop: call LLM → if tool calls → execute tools → repeat.
    """
    logger.info("[OrderAgent] Processing order query")

    llm_with_tools = ChatOpenAI(
        model=LLM_MODEL, temperature=0, 
    ).bind_tools(ORDER_TOOLS)

    # Build message context: system + conversation history
    messages = [SystemMessage(content=ORDER_SYSTEM_PROMPT)] + list(state.get("messages", []))

    # Agentic loop: LLM → tool execution → LLM → ... → final answer
    max_iterations = 5
    for _ in range(max_iterations):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        # If no tool calls, we have the final answer
        if not response.tool_calls:
            break

        # Execute each tool call
        from langchain_core.messages import ToolMessage
        for tc in response.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            tool_fn   = next((t for t in ORDER_TOOLS if t.name == tool_name), None)
            if tool_fn:
                result = tool_fn.invoke(tool_args)
                messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
                logger.debug(f"[OrderAgent] Tool {tool_name}({tool_args}) → {str(result)[:100]}")

    final_response = response.content if hasattr(response, "content") else str(response)
    logger.info(f"[OrderAgent] Done: {final_response[:80]}...")

    return {
        **state,
        "order_result":   final_response,
        "final_response": final_response,
        "current_stage":  "order_done",
    }
