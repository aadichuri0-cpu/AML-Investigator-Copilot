
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-m3"


@lru_cache(maxsize=1)
def load_embedding_model():
    """
    Load BGE-M3 once and reuse it.
    """
    return SentenceTransformer(MODEL_NAME)


def generate_embeddings(texts: list[str]) -> np.ndarray:
    """
    Convert text chunks into dense numerical vectors.
    """

    if not texts:
        raise ValueError("Cannot generate embeddings for empty input.")

    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("Every input must be a non-empty string.")

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings

