# app/services/embedding_service.py
from sentence_transformers import SentenceTransformer
import numpy as np

# choose lightweight model for speed: change if you have GPU
_MODEL = SentenceTransformer("all-MiniLM-L6-v2")

def embed_texts(texts):
    """
    Return numpy array list-like of embeddings for the given texts.
    """
    if not texts:
        return []
    embs = _MODEL.encode(list(texts), show_progress_bar=False)
    # ensure python list of lists
    return [list(map(float, e)) for e in np.array(embs)]
