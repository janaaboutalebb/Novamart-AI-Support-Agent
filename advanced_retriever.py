"""
rag/advanced_retriever.py
=========================
Advanced RAG retriever implementing three improvements over the naive baseline:

1. HYBRID SEARCH: Combines BM25 sparse retrieval with dense (semantic) retrieval
   using Reciprocal Rank Fusion (RRF).
   WHY: Dense-only retrieval misses exact keyword matches (e.g. "SKU NM-WEP-001",
   "Section 8 refund threshold"). BM25 catches these. RRF merges the two ranked
   lists without requiring score normalization.

2. METADATA FILTERING: Pre-filters the collection by doc_type or category when
   the query intent is known (e.g. a returns question → filter to doc_type=policy).
   WHY: Reduces noise from irrelevant document types and improves precision.

3. RERANKING: After hybrid fusion, applies FlashRank cross-encoder reranking
   to the top candidates before returning the final top-k.
   WHY: Embedding similarity is a coarse filter. A cross-encoder reads the full
   query + document pair and produces a more accurate relevance score.

Trade-offs documented for oral exam:
- Hybrid + reranking adds ~200-400ms latency over naive retrieval.
- BM25 requires keeping all documents in memory; acceptable at our corpus size.
- Cross-encoder models are accurate but slow at large k; we rerank top-20 → return top-5.
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
from flashrank import Ranker, RerankRequest
from loguru import logger

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
COLLECTION_NAME    = "novamart_docs"
EMBEDDING_MODEL    = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_API_KEY     = os.getenv("OPENAI_API_KEY")

# How many candidates to pull from each retriever before RRF + reranking
DENSE_FETCH   = 20
BM25_FETCH    = 20
FINAL_TOP_K   = 5
RRF_K         = 60  # RRF damping constant; k=60 is the standard


def reciprocal_rank_fusion(
    ranked_lists: List[List[str]],
    k: int = RRF_K,
) -> List[str]:
    """
    Merge multiple ranked lists of document IDs using Reciprocal Rank Fusion.

    Score(d) = sum over lists of: 1 / (k + rank_of_d_in_list)
    Documents appearing in multiple lists get higher scores.
    """
    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    # Sort by descending RRF score
    return sorted(scores, key=lambda d: scores[d], reverse=True)


class AdvancedRetriever:
    """
    Hybrid retriever: BM25 + dense semantic search, merged via RRF, reranked.

    Supports optional metadata filtering for precision improvement.
    """

    def __init__(self, final_top_k: int = FINAL_TOP_K):
        self.final_top_k = final_top_k
        self._collection, self._all_docs = self._load_collection_and_docs()
        self._bm25_index, self._bm25_ids  = self._build_bm25_index()
        self._reranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="/tmp/flashrank")
        logger.info("AdvancedRetriever initialized (BM25 + dense + reranking)")

    def _load_collection_and_docs(self):
        """Load ChromaDB collection and fetch all documents for BM25."""
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        collection = client.get_collection(name=COLLECTION_NAME, embedding_function=emb_fn)

        # Fetch all documents for BM25 index (runs once at startup)
        all_results = collection.get(include=["documents", "metadatas"])
        all_docs = {
            id_: {"text": doc, "metadata": meta}
            for id_, doc, meta in zip(
                all_results["ids"],
                all_results["documents"],
                all_results["metadatas"],
            )
        }
        logger.info(f"Loaded {len(all_docs)} documents from ChromaDB")
        return collection, all_docs

    def _build_bm25_index(self):
        """Build a BM25Okapi index over all document texts."""
        ids   = list(self._all_docs.keys())
        texts = [self._all_docs[i]["text"] for i in ids]
        tokenized = [t.lower().split() for t in texts]
        index = BM25Okapi(tokenized)
        logger.info("BM25 index built")
        return index, ids

    def _bm25_search(
        self,
        query: str,
        metadata_filter: Optional[Dict[str, str]] = None,
        n: int = BM25_FETCH,
    ) -> List[str]:
        """Return top-n doc IDs from BM25, optionally filtered by metadata."""
        tokenized_query = query.lower().split()
        scores = self._bm25_index.get_scores(tokenized_query)

        # Pair (id, score) and apply metadata filter
        ranked = sorted(
            [
                (self._bm25_ids[i], scores[i])
                for i in range(len(self._bm25_ids))
                if metadata_filter is None or all(
                    self._all_docs[self._bm25_ids[i]]["metadata"].get(k) == v
                    for k, v in metadata_filter.items()
                )
            ],
            key=lambda x: x[1],
            reverse=True,
        )
        return [doc_id for doc_id, _ in ranked[:n]]

    def _dense_search(
        self,
        query: str,
        metadata_filter: Optional[Dict[str, str]] = None,
        n: int = DENSE_FETCH,
    ) -> List[str]:
        """Return top-n doc IDs from dense semantic search in ChromaDB."""
        where_clause = (
            {"$and": [{k: {"$eq": v}} for k, v in metadata_filter.items()]}
            if metadata_filter and len(metadata_filter) > 1
            else ({list(metadata_filter.keys())[0]: {"$eq": list(metadata_filter.values())[0]}}
                  if metadata_filter else None)
        )

        kwargs = dict(query_texts=[query], n_results=n)
        if where_clause:
            kwargs["where"] = where_clause

        results = self._collection.query(**kwargs)
        return results["ids"][0]

    def retrieve(
        self,
        query: str,
        metadata_filter: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Full advanced retrieval pipeline:
          1. BM25 sparse search
          2. Dense semantic search
          3. RRF fusion of ranked lists
          4. FlashRank cross-encoder reranking
          5. Return final_top_k results

        Args:
            query:           The user query string.
            metadata_filter: Optional dict like {"doc_type": "policy"} to narrow
                             the retrieval space before fusion.

        Returns:
            List of dicts with keys: text, metadata, rerank_score
        """
        # Step 1 & 2: sparse + dense retrieval
        bm25_ids  = self._bm25_search(query, metadata_filter)
        dense_ids = self._dense_search(query, metadata_filter)

        # Step 3: Reciprocal Rank Fusion
        fused_ids = reciprocal_rank_fusion([dense_ids, bm25_ids])
        # Take top-20 candidates for reranking
        candidates_ids = fused_ids[:20]

        # Step 4: Prepare candidates for FlashRank
        passages = [
            {
                "id":   doc_id,
                "text": self._all_docs[doc_id]["text"],
            }
            for doc_id in candidates_ids
            if doc_id in self._all_docs
        ]

        rerank_request = RerankRequest(query=query, passages=passages)
        reranked = self._reranker.rerank(rerank_request)

        # Step 5: Build final result list
        final_results = []
        for item in reranked[: self.final_top_k]:
            doc_id = item["id"]
            final_results.append({
                "text":          self._all_docs[doc_id]["text"],
                "metadata":      self._all_docs[doc_id]["metadata"],
                "rerank_score":  float(item["score"]),
            })

        logger.debug(
            f"Advanced retrieval: '{query[:60]}...' → "
            f"BM25:{len(bm25_ids)}, Dense:{len(dense_ids)}, "
            f"Fused:{len(candidates_ids)}, Final:{len(final_results)}"
        )
        return final_results

    def retrieve_as_string(
        self,
        query: str,
        metadata_filter: Optional[Dict[str, str]] = None,
    ) -> str:
        """Convenience: retrieve and join chunks into a single context string."""
        chunks = self.retrieve(query, metadata_filter)
        return "\n\n---\n\n".join(c["text"] for c in chunks)


if __name__ == "__main__":
    retriever = AdvancedRetriever()
    q = "Can I return my earbuds if I opened the box?"
    results = retriever.retrieve(q, metadata_filter={"doc_type": "policy"})
    print(f"\nQuery: {q}")
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] rerank_score={r['rerank_score']:.4f} | {r['metadata']['source']}")
        print(r["text"][:250])
