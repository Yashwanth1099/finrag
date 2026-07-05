# tools.py
"""
LangChain tools exposed to the finance ReAct agent.

Tool 1: list_books_info    -> all books (name, author, chapter/index summary)
Tool 2: text_search        -> cosine similarity search (k=8)
Tool 3: filtered_search    -> cosine search filtered by book_name and/or author
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from typing import Optional
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from search import get_db   # reuse the singleton DB loader from search.py


# ----------------------------------------------------------------------
# Helper: format retrieved docs into a compact string for the LLM
# ----------------------------------------------------------------------
def _format_hits(scored):
    if not scored:
        return "No matching passages found."
    lines = []
    for i, (doc, sim) in enumerate(scored, 1):
        m = doc.metadata
        snippet = doc.page_content.strip().replace("\n", " ")[:350]
        lines.append(
            f"[{i}] (score {sim:.3f}) {m.get('book_name')} by {m.get('author')} "
            f"| p.{m.get('page_number')} | {m.get('chapter')}\n{snippet}"
        )
    return "\n\n".join(lines)


def _cosine(query, k=8, where=None):
    """Run cosine search and return list[(Document, similarity)]."""
    db = get_db()
    results = db.similarity_search_with_score(query, k=k, filter=where)
    return sorted([(d, 1.0 - dist) for d, dist in results],
                  key=lambda x: x[1], reverse=True)


# ----------------------------------------------------------------------
# TOOL 1: Fetch all books information
# ----------------------------------------------------------------------
@tool
def list_books_info() -> str:
    """Return information about all available finance books: book name, author,
    and a summary of the chapters/index contained in the knowledge base.
    Use this when the user asks what books/authors are available or wants an
    overview of the library."""
    db = get_db()
    data = db.get(include=["metadatas"])

    library = {}   # book_name -> {"author": ..., "chapters": set(), "pages": int}
    for m in data["metadatas"]:
        book = m.get("book_name", "Unknown")
        entry = library.setdefault(book, {"author": m.get("author", "Unknown"),
                                          "chapters": set(), "pages": 0})
        entry["chapters"].add(m.get("chapter", "Unknown"))
        entry["pages"] += 1

    if not library:
        return "The knowledge base is empty."

    out = [f"Available finance books ({len(library)}):\n"]
    for book, info in library.items():
        chapters = sorted(c for c in info["chapters"] if c and c != "Unknown")
        chapter_summary = ", ".join(chapters[:12]) if chapters else "N/A"
        out.append(
            f"• '{book}' by {info['author']}\n"
            f"    indexed chunks: {info['pages']}\n"
            f"    chapters/index: {chapter_summary}"
        )
    return "\n".join(out)


# ----------------------------------------------------------------------
# TOOL 2: Normal text search (cosine, k=8)
# ----------------------------------------------------------------------
@tool
def text_search(query: str) -> str:
    """Search the finance books by meaning using cosine similarity and return
    the top 8 most relevant passages. Use this for general conceptual questions
    when no specific book or author is mentioned.
    Example: 'what is the margin of safety?'"""
    scored = _cosine(query, k=8)
    return _format_hits(scored)


# ----------------------------------------------------------------------
# TOOL 3: Filtered search (by book_name and/or author)
# ----------------------------------------------------------------------
class FilteredSearchInput(BaseModel):
    query: str = Field(description="The semantic search query text.")
    book_name: Optional[str] = Field(
        None, description="Exact book title to restrict the search to.")
    author: Optional[str] = Field(
        None, description="Exact author name to restrict the search to.")


@tool(args_schema=FilteredSearchInput)
def filtered_search(query: str,
                    book_name: Optional[str] = None,
                    author: Optional[str] = None) -> str:
    """Cosine-similarity search (top 8) restricted to a specific book and/or
    author. Use this when the user names a particular book or author.
    Example: 'What does Benjamin Graham say about risk?' -> author='Benjamin Graham'."""
    conditions = []
    if book_name: conditions.append({"book_name": book_name})
    if author:    conditions.append({"author": author})

    if not conditions:
        where = None
    elif len(conditions) == 1:
        where = conditions[0]
    else:
        where = {"$and": conditions}

    scored = _cosine(query, k=8, where=where)
    header = f"(filtered by book={book_name!r}, author={author!r})\n"
    return header + _format_hits(scored)


# Export list for the agent
TOOLS = [list_books_info, text_search, filtered_search]
