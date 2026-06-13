"""
agents/faq_agent.py
===================
FAQ & Product Agent — answers product questions, shipping FAQs, and general inquiries.

Implements full Agentic RAG: the agent first decides whether retrieval is needed,
then selects the appropriate metadata filter (catalog vs faq), retrieves, and answers.

For product questions, uses metadata_filter={"doc_type": "catalog"}.
For policy/process questions (shipping time, payment methods), uses {"doc_type": "faq"}.
For mixed questions, uses no filter (searches all docs).
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq as ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from loguru import logger

from agents.state import SupportState

LLM_MODEL      = os.getenv("LLM_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

FAQ_SYSTEM_PROMPT = """You are NovaMart's Product & FAQ specialist.
Your job is to answer questions about products, features, compatibility, and general store information.

Guidelines:
1. Base all answers on the retrieved context. Do not invent specifications.
2. If the product is not in our catalog, say so and offer to check if we carry similar items.
3. For comparison questions (e.g., "which is better?"), provide objective spec comparisons.
4. Keep answers conversational but accurate. Use bullet points for specs.
5. Always mention the product SKU and price when relevant."""

CATEGORY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Classify this customer question into ONE category:
CATALOG    - asking about a specific product's specs, features, price, availability, SKU
FAQ        - asking about shipping times, payment methods, account questions, general how-to
BOTH       - question touches product AND policy (e.g. "is the monitor returnable?")
NONE       - greeting, thanks, or clearly doesn't need document lookup

Reply with ONLY the category label."""),
    ("human", "Question: {question}"),
])

FILTER_MAP = {
    "CATALOG": {"doc_type": "catalog"},
    "FAQ":     {"doc_type": "faq"},
    "BOTH":    None,
    "NONE":    None,
}


def faq_agent_node(state: SupportState) -> SupportState:
    """
    Handles FAQ and product questions with agentic RAG selection.
    """
    logger.info("[FAQAgent] Processing FAQ/product query")

    messages = state.get("messages", [])
    latest_message = ""
    for msg in reversed(messages):
        if hasattr(msg, "type") and msg.type == "human":
            latest_message = msg.content
            break

    llm = ChatOpenAI(model=LLM_MODEL, temperature=0,)

    # Agentic RAG: decide category and filter
    category_chain = CATEGORY_PROMPT | llm | StrOutputParser()
    category = category_chain.invoke({"question": latest_message}).strip()
    logger.debug(f"[FAQAgent] Category: {category}")

    if category == "NONE":
        # No retrieval needed — answer from LLM knowledge
        simple_prompt = f"{FAQ_SYSTEM_PROMPT}\n\nCustomer: {latest_message}"
        response = llm.invoke(simple_prompt)
        return {
            **state,
            "faq_result":     response.content,
            "final_response": response.content,
            "retrieved_chunks": [],
            "retrieval_type":   "none",
            "current_stage":    "faq_done",
        }

    metadata_filter = FILTER_MAP.get(category)

    # Retrieve with advanced RAG
    from rag.rag_chain import get_advanced_chain
    rag_chain = get_advanced_chain()
    rag_result = rag_chain(
        question=latest_message,
        metadata_filter=metadata_filter,
    )

    context = "\n\n---\n\n".join(c["text"] for c in rag_result["context_chunks"])
    chunks  = rag_result["context_chunks"]

    prompt = f"""{FAQ_SYSTEM_PROMPT}

Retrieved Context:
{context}

Customer Question: {latest_message}

Answer based strictly on the retrieved context above."""

    response = llm.invoke(prompt)
    final_response = response.content

    logger.info(f"[FAQAgent] Done: {final_response[:80]}...")

    return {
        **state,
        "faq_result":       final_response,
        "final_response":   final_response,
        "retrieved_chunks": chunks,
        "retrieval_type":   "advanced",
        "current_stage":    "faq_done",
    }
