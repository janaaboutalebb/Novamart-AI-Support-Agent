"""
rag/rag_chain.py
================
Wraps both retrievers (naive and advanced) into callable LangChain chains
that agents can use. Also implements agentic RAG decision logic: the agent
decides whether to retrieve at all, or answer from context alone.

Agentic RAG:
- If the question is purely conversational ("thanks", "bye", "hello") → skip retrieval
- If the question references an order ID → route to order tools, not RAG
- Otherwise → retrieve

This file is the single interface point for all agent retrieval calls.
"""

import os
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq as ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from loguru import logger

LLM_MODEL  = os.getenv("LLM_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Lazy imports of retrievers (avoid loading ChromaDB twice at module level)
_naive_retriever    = None
_advanced_retriever = None


def get_naive_retriever():
    global _naive_retriever
    if _naive_retriever is None:
        from rag.naive_retriever import NaiveRetriever
        _naive_retriever = NaiveRetriever()
    return _naive_retriever


def get_advanced_retriever():
    global _advanced_retriever
    if _advanced_retriever is None:
        from rag.advanced_retriever import AdvancedRetriever
        _advanced_retriever = AdvancedRetriever()
    return _advanced_retriever


# ── RAG prompts ───────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are NovaMart's helpful AI support assistant.
Answer the customer's question using ONLY the information in the retrieved context below.
If the context does not contain the answer, say: "I don't have specific information about
that in our current policies. Let me connect you with a team member who can help."
Do NOT make up policies, prices, or procedures not present in the context.
Always be polite, concise, and professional."""

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human",  "Retrieved context:\n\n{context}\n\nCustomer question: {question}"),
])

# ── Agentic RAG: decide whether to retrieve ───────────────────────────────────
RETRIEVAL_DECISION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a retrieval router for a customer support system.
Classify whether the customer message requires retrieving policy/FAQ/product documents.

Output EXACTLY one of:
- RETRIEVE_POLICY    (question about returns, refunds, shipping, warranty, store rules)
- RETRIEVE_FAQ       (question about products, specs, compatibility, how-to)
- RETRIEVE_CATALOG   (question about a specific product's features, availability, price)
- NO_RETRIEVAL       (greeting, thanks, order ID question, complaint with no policy query,
                       or follow-up that can be answered from conversation history)
"""),
    ("human", "Customer message: {message}"),
])

CATEGORY_TO_METADATA = {
    "RETRIEVE_POLICY":  {"doc_type": "policy"},
    "RETRIEVE_FAQ":     {"doc_type": "faq"},
    "RETRIEVE_CATALOG": {"doc_type": "catalog"},
}


def decide_retrieval(message: str, llm: ChatOpenAI) -> Optional[dict]:
    """
    Agentic RAG decision: return metadata_filter dict if retrieval is needed,
    or None if no retrieval is required.
    """
    chain   = RETRIEVAL_DECISION_PROMPT | llm | StrOutputParser()
    decision = chain.invoke({"message": message}).strip()
    logger.debug(f"Retrieval decision for '{message[:50]}': {decision}")
    return CATEGORY_TO_METADATA.get(decision)  # None if NO_RETRIEVAL


def build_rag_chain(use_advanced: bool = True):
    """
    Build and return a callable RAG chain.

    Args:
        use_advanced: If True, use hybrid+reranking retriever. If False, use naive baseline.

    Returns:
        A callable that takes {question, metadata_filter} and returns an answer string.
    """
    llm      = ChatOpenAI(model=LLM_MODEL, temperature=0,)
    retriever = get_advanced_retriever() if use_advanced else get_naive_retriever()
    chain    = RAG_PROMPT | llm | StrOutputParser()

    def run(question: str, metadata_filter: Optional[dict] = None) -> dict:
        """
        Run the full RAG pipeline for a customer question.

        Returns:
            dict with keys: answer, context_chunks, retrieval_type
        """
        # Agentic RAG: decide whether to retrieve at all
        if metadata_filter is None:
            metadata_filter = decide_retrieval(question, llm)

        if metadata_filter is None:
            # No retrieval needed — answer from LLM knowledge + conversation
            answer = llm.invoke(f"Answer this customer support question: {question}").content
            return {"answer": answer, "context_chunks": [], "retrieval_type": "none"}

        # Retrieve context
        if use_advanced:
            chunks   = retriever.retrieve(question, metadata_filter)
            context  = "\n\n---\n\n".join(c["text"] for c in chunks)
        else:
            chunks   = retriever.retrieve(question)
            context  = "\n\n---\n\n".join(c["text"] for c in chunks)

        answer = chain.invoke({"context": context, "question": question})
        return {
            "answer":          answer,
            "context_chunks":  chunks,
            "retrieval_type":  "advanced" if use_advanced else "naive",
        }

    return run


# Singletons for agent imports
_advanced_chain = None
_naive_chain    = None

def get_advanced_chain():
    global _advanced_chain
    if _advanced_chain is None:
        _advanced_chain = build_rag_chain(use_advanced=True)
    return _advanced_chain

def get_naive_chain():
    global _naive_chain
    if _naive_chain is None:
        _naive_chain = build_rag_chain(use_advanced=False)
    return _naive_chain
