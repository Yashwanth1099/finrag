import os

# --- Paths (all local) ---
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
DATA_DIR         = os.path.join(BASE_DIR, "data")
CHROMA_DIR       = os.path.join(BASE_DIR, "chroma_db")      # local vector DB
LOG_DIR          = os.path.join(BASE_DIR, "logs")
EMBED_MODEL_PATH = os.path.join(BASE_DIR, "models", "embeddinggemma-300m")

COLLECTION_NAME  = "finance_books"

# --- Chunking ---
CHUNK_SIZE       = 1000
CHUNK_OVERLAP    = 150
EMBED_BATCH_SIZE = 32   # how many chunks to embed at once

# --- Book manifest: attach known metadata per file ---
BOOK_MANIFEST = {}

for book in os.listdir(f"{DATA_DIR}"):
    if not book.startswith("."):
        author = book.split(" - ")[0].strip()
        book_name = book.split(" - ")[1].strip()

        BOOK_MANIFEST[book] = {
            "book_name": book_name,
            "author": author,
        }
