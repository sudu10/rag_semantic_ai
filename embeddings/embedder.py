import logging
import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

logger = logging.getLogger(__name__)

class Embedder:
    """
    Converts text chunks into dense vector embeddings using sentence-transformers.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model_name = model_name
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding model loaded. Dimension: {self.dimension}")

    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Embed a single string or a list of strings."""
        if isinstance(texts, str):
            texts = [texts]
        logger.debug(f"Embedding {len(texts)} text(s)")
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string and return a 1-D array."""
        return self.embed(query)[0]

    def embed_documents(self, chunks: List[str]) -> np.ndarray:
        """Embed a list of document chunks."""
        return self.embed(chunks)
