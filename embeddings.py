# embeddings.py
import os
os.environ["HF_HUB_OFFLINE"] = "1"        # guarantee no network calls
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from langchain_huggingface import HuggingFaceEmbeddings
from config import EMBED_MODEL_PATH, EMBED_BATCH_SIZE


def get_embeddings():
    """Load EmbeddingGemma-300M from local disk."""
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL_PATH,
        model_kwargs={"device": "cpu"},          # "cuda" if GPU available
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": EMBED_BATCH_SIZE,
        },
    )
