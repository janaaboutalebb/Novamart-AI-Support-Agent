"""
rag/ingest.py
=============
Ingests all policy, FAQ, and product catalog documents into ChromaDB.

Design decisions:
- RecursiveCharacterTextSplitter with 512-token chunks and 64-token overlap.
  WHY: Policy docs have natural paragraph breaks; recursive splitting respects them.
  Overlap ensures that sentences split across chunks still have context on both sides.
  Alternative: semantic chunking — but it adds latency and ChromaDB stores enough
  metadata to handle boundary issues with overlap.
- We tag every chunk with metadata (source, category, doc_type) so the advanced
  retriever can use metadata filtering without embedding overhead.
- Two collections: "documents" (policies/FAQ/catalog) for RAG, separate from orders.

Run:
    python rag/ingest.py
"""

import os
import sys
import json
from pathlib import Path
from typing import List

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

import chromadb
from chromadb.utils import embedding_functions
from langchain.text_splitter import RecursiveCharacterTextSplitter
from loguru import logger

# ── Config ────────────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
COLLECTION_NAME    = "novamart_docs"
EMBEDDING_MODEL    = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_API_KEY     = os.getenv("OPENAI_API_KEY")

# Chunking strategy: 512 chars ≈ 100-130 tokens; overlap = 64 chars
CHUNK_SIZE    = 512
CHUNK_OVERLAP = 64

DATA_DIR = Path(__file__).parent.parent / "data"

# Documents to ingest: (file_path, doc_type, category)
DOCUMENT_SOURCES = [
    (DATA_DIR / "policies" / "shipping_policy.txt",  "policy",  "shipping"),
    (DATA_DIR / "policies" / "returns_policy.txt",   "policy",  "returns"),
    (DATA_DIR / "policies" / "warranty_policy.txt",  "policy",  "warranty"),
    (DATA_DIR / "faq"      / "faq.txt",               "faq",     "general"),
    (DATA_DIR / "faq"      / "product_catalog.txt",   "catalog", "products"),
]


def load_and_chunk_documents() -> List[dict]:
    """
    Load all source files, split into chunks, attach metadata.

    Returns a list of dicts with keys: id, text, metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for file_path, doc_type, category in DOCUMENT_SOURCES:
        if not file_path.exists():
            logger.warning(f"File not found, skipping: {file_path}")
            continue

        raw_text = file_path.read_text(encoding="utf-8", errors="ignore")
        splits   = splitter.split_text(raw_text)
        filename = file_path.name

        for i, chunk_text in enumerate(splits):
            chunk_id = f"{filename}__chunk_{i:04d}"
            chunks.append({
                "id":   chunk_id,
                "text": chunk_text,
                "metadata": {
                    "source":   filename,
                    "doc_type": doc_type,   # "policy" | "faq" | "catalog"
                    "category": category,   # "shipping" | "returns" | etc.
                    "chunk_index": i,
                    "total_chunks": len(splits),
                },
            })

        logger.info(f"  {filename}: {len(splits)} chunks")

    return chunks


def build_collection(chunks: List[dict]) -> chromadb.Collection:
    """
    Create (or reset) the ChromaDB collection and upsert all chunks.
    Uses OpenAI embeddings via chromadb's built-in embedding function.
    """
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

    # Use OpenAI embeddings
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

    # Delete and recreate to ensure a clean index on re-run
    try:
        client.delete_collection(COLLECTION_NAME)
        logger.info(f"Deleted existing collection '{COLLECTION_NAME}'")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"},
    )

    # Upsert in batches of 100 (ChromaDB best practice)
    batch_size = 100
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.upsert(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
        )

    logger.success(f"Upserted {len(chunks)} chunks into '{COLLECTION_NAME}'")
    return collection


def main():
    logger.info("Starting document ingestion pipeline")
    logger.info(f"ChromaDB persist dir: {CHROMA_PERSIST_DIR}")
    logger.info(f"Chunk size: {CHUNK_SIZE} chars, overlap: {CHUNK_OVERLAP} chars")

    chunks = load_and_chunk_documents()
    logger.info(f"Total chunks to index: {len(chunks)}")

    collection = build_collection(chunks)

    # Sanity check
    count = collection.count()
    logger.success(f"Collection '{COLLECTION_NAME}' now contains {count} documents.")

    # Print breakdown
    from collections import Counter
    doc_types = Counter(c["metadata"]["doc_type"] for c in chunks)
    for dt, cnt in doc_types.items():
        logger.info(f"  doc_type={dt}: {cnt} chunks")


if __name__ == "__main__":
    main()
