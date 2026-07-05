# search.py
"""
Search utilities for the Finance RAG vector DB.

Provides:
  1. cosine_search()      -> pure semantic (cosine) search + pretty print
  2. metadata_search()    -> cosine search restricted by metadata filters
  3. cosine_similarity()  -> raw vector math (debugging / re-ranking)
  + manual_cosine_demo()  -> compare a query vs candidate text directly

All queries run against the LOCAL persisted ChromaDB using the
locally-downloaded EmbeddingGemma-300M model.
"""

import os
# Guarantee fully offline (no HF network calls) — must be set before HF imports
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
from langchain_chroma import Chroma

from embeddings import get_embeddings
from config import CHROMA_DIR, COLLECTION_NAME


# ----------------------------------------------------------------------
# Lazy singletons: load embeddings + DB once, reuse across calls
# ----------------------------------------------------------------------
_embeddings = None
_vectordb = None


def get_db():
    """Load (once) and return the persisted local Chroma vector store."""
    global _embeddings, _vectordb
    if _vectordb is None:
        _embeddings = get_embeddings()
        _vectordb = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DIR,
            embedding_function=_embeddings,
        )
    return _vectordb


def get_embedder():
    """Return the shared embeddings object (loads DB/model if needed)."""
    get_db()
    return _embeddings


# ----------------------------------------------------------------------
# Internal: pretty-print a list of (Document, similarity) tuples
# ----------------------------------------------------------------------
def _print_results(query, scored, extra_header=""):
    print(f"\n🔎 Query: {query!r}")
    if extra_header:
        print(f"   {extra_header}")
    print(f"   Returned {len(scored)} result(s)\n")
    print("=" * 80)

    if not scored:
        print("No results found.")
        print("=" * 80)
        return

    for rank, (doc, sim) in enumerate(scored, start=1):
        m = doc.metadata
        print(f"\n#{rank}  |  similarity: {sim:.4f}")
        print(f"📘 {m.get('book_name', 'Unknown')}  —  {m.get('author', 'Unknown')}")
        print(f"   page {m.get('page_number', '?')} | chapter: {m.get('chapter', 'Unknown')}")
        print("-" * 80)
        snippet = doc.page_content.strip().replace("\n", " ")
        print(snippet[:400] + ("..." if len(snippet) > 400 else ""))
        print("=" * 80)


# ----------------------------------------------------------------------
# Function 1: Cosine similarity search + pretty print
# ----------------------------------------------------------------------
def cosine_search(query: str, k: int = 4, min_score: float = 0.0):
    """
    Perform cosine-similarity search over the finance books and print results.

    Args:
        query:     natural-language search text
        k:         number of results to return
        min_score: filter out results below this cosine similarity (0-1)

    Returns:
        list of (Document, similarity_score) tuples
    """
    db = get_db()
    results = db.similarity_search_with_score(query, k=k)  # (Document, distance)

    scored = []
    for doc, distance in results:
        similarity = 1.0 - distance          # cosine distance -> similarity
        if similarity >= min_score:
            scored.append((doc, similarity))

    scored.sort(key=lambda x: x[1], reverse=True)
    _print_results(query, scored, extra_header="(cosine similarity)")
    return scored


# ----------------------------------------------------------------------
# Function 2: Search with metadata filters
# ----------------------------------------------------------------------
def metadata_search(query: str,
                    book_name: str = None,
                    author: str = None,
                    chapter: str = None,
                    page_number: int = None,
                    k: int = 4):
    """
    Cosine search restricted by metadata filters (AND-combined), with pretty print.
    """
    db = get_db()

    conditions = []
    if book_name:   conditions.append({"book_name": book_name})
    if author:      conditions.append({"author": author})
    if chapter:     conditions.append({"chapter": chapter})
    if page_number: conditions.append({"page_number": page_number})

    if not conditions:
        where = None
    elif len(conditions) == 1:
        where = conditions[0]
    else:
        where = {"$and": conditions}          # Chroma needs $and for multiple

    results = db.similarity_search_with_score(query, k=k, filter=where)
    scored = sorted(
        [(doc, 1.0 - dist) for doc, dist in results],
        key=lambda x: x[1], reverse=True,
    )

    active = {kk: vv for kk, vv in {
        "book_name": book_name, "author": author,
        "chapter": chapter, "page_number": page_number,
    }.items() if vv}

    _print_results(query, scored, extra_header=f"Filters: {active if active else 'none'}")
    return scored


# ----------------------------------------------------------------------
# Function 3: Manual cosine similarity (raw vector math)
# ----------------------------------------------------------------------
def cosine_similarity(vec_a, vec_b) -> float:
    """Cosine similarity between two vectors: (A·B) / (||A|| * ||B||)."""
    a, b = np.array(vec_a), np.array(vec_b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def manual_cosine_demo(query: str, candidate_text: str) -> float:
    """Embed a query and a candidate string, then print their cosine similarity."""
    emb = get_embedder()
    q_vec = emb.embed_query(query)
    d_vec = emb.embed_query(candidate_text)
    sim = cosine_similarity(q_vec, d_vec)
    print(f"\nQuery     : {query!r}")
    print(f"Candidate : {candidate_text!r}")
    print(f"Cosine similarity: {sim:.4f}")
    return sim
