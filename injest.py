# ingest.py
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import re
import hashlib
import logging
from datetime import datetime

import fitz  # PyMuPDF
from tqdm import tqdm

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from config import (
    DATA_DIR, CHROMA_DIR, LOG_DIR, COLLECTION_NAME,
    BOOK_MANIFEST, CHUNK_SIZE, CHUNK_OVERLAP,
)
from embeddings import get_embeddings


# ----------------------------------------------------------------------
# Logging setup
# ----------------------------------------------------------------------
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "ingestion.log")),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("ingest")


# ----------------------------------------------------------------------
# Stage 1: Chapter map from PDF's Table of Contents (accurate)
# ----------------------------------------------------------------------
def build_chapter_map(pdf_path: str) -> dict:
    """Use the PDF bookmarks/TOC to map page_number -> chapter title."""
    chapter_map = {}
    try:
        doc = fitz.open(pdf_path)
        toc = doc.get_toc()  # [[level, title, page], ...]
        # Sort entries by page; fill forward so each page inherits its chapter
        toc_sorted = sorted([t for t in toc if t[1]], key=lambda x: x[2])
        for _, title, start_page in toc_sorted:
            chapter_map[start_page] = title.strip()
        doc.close()
    except Exception as e:
        log.warning(f"No TOC for {os.path.basename(pdf_path)}: {e}")
    return chapter_map


def resolve_chapter(chapter_map: dict, page_num: int, fallback_text: str) -> str:
    """Find the most recent chapter title at or before this page."""
    if chapter_map:
        candidates = [p for p in chapter_map if p <= page_num]
        if candidates:
            return chapter_map[max(candidates)]
    # Fallback: regex on page text
    m = re.search(r"(CHAPTER\s+[\dIVXLC]+)", fallback_text, re.IGNORECASE)
    return m.group(1).title() if m else "Unknown"


# ----------------------------------------------------------------------
# Stage 2: Extract pages -> Documents with metadata
# ----------------------------------------------------------------------
def extract_pages(filename: str, meta: dict) -> list[Document]:
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        log.warning(f"Missing file, skipping: {path}")
        return []

    chapter_map = build_chapter_map(path)
    docs = []
    doc = fitz.open(path)

    for i, page in enumerate(doc):
        page_num = i + 1
        text = page.get_text("text").strip()
        if not text:                       # skip blank/image-only pages
            continue

        docs.append(Document(
            page_content=text,
            metadata={
                "book_name":  meta["book_name"],
                "author":     meta["author"],
                "page_number": page_num,
                "chapter":    resolve_chapter(chapter_map, page_num, text),
                "source_file": filename,
            },
        ))
    doc.close()
    log.info(f"Extracted {len(docs)} non-empty pages from '{meta['book_name']}'")
    return docs


# ----------------------------------------------------------------------
# Stage 3: Chunk documents (metadata is preserved automatically)
# ----------------------------------------------------------------------
def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    # Add a stable, unique ID per chunk (used for dedup + upsert)
    for c in chunks:
        raw = f"{c.metadata['source_file']}|{c.metadata['page_number']}|{c.page_content}"
        c.metadata["chunk_uid"] = hashlib.md5(raw.encode()).hexdigest()
    return chunks


# ----------------------------------------------------------------------
# Stage 4: Persist to local Chroma (idempotent via chunk_uid as ID)
# ----------------------------------------------------------------------
def get_vectorstore(embeddings):
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,       # ← saved to local disk
    )


def already_ingested(vectordb, filename: str) -> bool:
    """Skip books already present in the DB."""
    existing = vectordb.get(where={"source_file": filename}, limit=1)
    return len(existing.get("ids", [])) > 0


# ----------------------------------------------------------------------
# Orchestrator
# ----------------------------------------------------------------------
def run_pipeline(force: bool = False):
    start = datetime.now()
    log.info("=" * 60)
    log.info("Starting ingestion pipeline")

    log.info("Loading local EmbeddingGemma-300M ...")
    embeddings = get_embeddings()
    vectordb = get_vectorstore(embeddings)

    total_chunks = 0
    for filename, meta in BOOK_MANIFEST.items():

        if not force and already_ingested(vectordb, filename):
            log.info(f"⏩ '{meta['book_name']}' already ingested — skipping.")
            continue

        # 1) extract  2) chunk
        pages = extract_pages(filename, meta)
        if not pages:
            continue
        chunks = chunk_documents(pages)

        # 3) embed + persist using deterministic IDs (idempotent upsert)
        ids = [c.metadata["chunk_uid"] for c in chunks]
        log.info(f"Embedding & storing {len(chunks)} chunks for '{meta['book_name']}' ...")

        for i in tqdm(range(0, len(chunks), 64), desc=meta["book_name"]):
            batch = chunks[i:i + 64]
            batch_ids = ids[i:i + 64]
            vectordb.add_documents(documents=batch, ids=batch_ids)

        total_chunks += len(chunks)
        log.info(f"✅ Stored '{meta['book_name']}' ({len(chunks)} chunks)")

    count = vectordb._collection.count()
    elapsed = (datetime.now() - start).total_seconds()
    log.info("-" * 60)
    log.info(f"Pipeline complete in {elapsed:.1f}s")
    log.info(f"New chunks this run: {total_chunks}")
    log.info(f"Total vectors in DB: {count}")
    log.info(f"Vector DB persisted at: {CHROMA_DIR}")
    log.info("=" * 60)

def get_vectorstore(embeddings):
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
        collection_metadata={"hnsw:space": "cosine"},   # ← cosine distance
    )

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Finance books ingestion pipeline")
    parser.add_argument("--force", action="store_true",
                        help="Re-ingest even if a book already exists in the DB")
    args = parser.parse_args()
    run_pipeline(force=args.force)
