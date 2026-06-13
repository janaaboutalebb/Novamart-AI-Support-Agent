"""
rag/naive_retriever.py
======================
Baseline naive RAG retriever: pure dense similarity search (top-k cosine).

WHY THIS EXISTS:
The rubric requires a baseline naive RAG score measured with RAGAS and compared
against the advanced pipeline. This class implements the simplest possible
retriever — embed the query, fetch the top-k most similar chunks — so we have
a clean baseline to beat.

WHAT MAKES IT "NAIVE":
1. No query transformation or HyDE
2. No reranking — raw cosine similarity determines order
3. No metadata filtering — all document types treated equally
4. No hybrid search — pure dense retrieval only
5. Fixed k=5 regardless of query type
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

import chromadb
from chromadb.utils import embedding_functions
from loguru import logger

# ── Config ────────────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
COLLECTION_NAME    = "novamart_docs"
EMBEDDING_MODEL    = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_API_KEY     = os.getenv("OPENAI_API_KEY")
DEFAULT_TOP_K      = 5


class NaiveRetriever:
    """
    Pure dense cosine-similarity retriever over ChromaDB.
    Used as the baseline RAG strategy.
    """

    def __init__(self, top_k: int = DEFAULT_TOP_K):
        self.top_k = top_k
        self._collection = self._load_collection()

    def _load_collection(self) -> chromadb.Collection:
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        return client.get_collection(name=COLLECTION_NAME, embedding_function=emb_fn)

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k most similar chunks for the given query.

        Returns:
            List of dicts with keys: text, metadata, distance
        """
        results = self._collection.query(
            query_texts=[query],
            n_results=self.top_k,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "text":     doc,
                "metadata": meta,
                "distance": dist,
                "score":    1 - dist,  # cosine similarity = 1 - distance
            })

        logger.debug(f"Naive retrieval: query='{query[:60]}...' → {len(chunks)} chunks")
        return chunks

    def retrieve_as_string(self, query: str) -> str:
        """Convenience method: retrieve and join chunk texts for direct LLM context."""
        chunks = self.retrieve(query)
        return "\n\n---\n\n".join(c["text"] for c in chunks)


if __name__ == "__main__":
    # Quick smoke test
    retriever = NaiveRetriever()
    query = "What is the return window for NovaMart?"
    results = retriever.retrieve(query)
    print(f"Query: {query}")
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] score={r['score']:.3f} source={r['metadata']['source']}")
        print(r["text"][:200])
