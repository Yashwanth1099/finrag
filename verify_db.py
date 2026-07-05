# verify_db.py
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from langchain_chroma import Chroma
from embeddings import get_embeddings
from config import CHROMA_DIR, COLLECTION_NAME

db = Chroma(collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DIR,
            embedding_function=get_embeddings())

print("Total vectors:", db._collection.count())

# Peek at stored metadata
sample = db.get(limit=3, include=["metadatas", "documents"])
for meta, text in zip(sample["metadatas"], sample["documents"]):
    print(f"\n📘 {meta['book_name']} | p.{meta['page_number']} | {meta['chapter']}")
    print(text[:150], "...")

# Try a semantic query
print("\n🔎 Test query:")
for d in db.similarity_search("what is margin of safety?", k=2):
    print(f"  - {d.metadata['book_name']} p.{d.metadata['page_number']}")
