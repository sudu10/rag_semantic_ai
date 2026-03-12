import os
import json
import logging
import numpy as np
import faiss
from typing import List, Dict, Any, Tuple

from config import FAISS_INDEX_PATH, FAISS_METADATA_PATH, TOP_K

logger = logging.getLogger(__name__)

class FAISSVectorDB:
    """
    Manages a FAISS flat index for storing and retrieving document embeddings.
    Metadata (chunk text + source) is stored in a parallel JSON file.
    """

    def __init__(
        self,
        dimension: int,
        index_path: str = FAISS_INDEX_PATH,
        metadata_path: str = FAISS_METADATA_PATH,
    ):
        self.dimension = dimension
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.metadata: List[Dict[str, Any]] = []

        if os.path.exists(index_path) and os.path.exists(metadata_path):
            logger.info("Loading existing FAISS index from disk")
            self.index = faiss.read_index(index_path)
            with open(metadata_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            logger.info(f"Loaded index with {self.index.ntotal} vectors")
        else:
            logger.info("Creating new FAISS flat-L2 index")
            self.index = faiss.IndexFlatL2(dimension)

    def add(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        """Add embeddings and corresponding metadata to the index."""
        assert len(embeddings) == len(metadata), "Embeddings and metadata must have equal length"
        embeddings = embeddings.astype("float32")
        self.index.add(embeddings)
        self.metadata.extend(metadata)
        logger.info(f"Added {len(embeddings)} vectors. Total: {self.index.ntotal}")

    def search(self, query_embedding: np.ndarray, top_k: int = TOP_K) -> List[Dict[str, Any]]:
        """Return top_k most similar documents with distance scores."""
        query = query_embedding.astype("float32").reshape(1, -1)
        distances, indices = self.index.search(query, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            result = dict(self.metadata[idx])
            result["score"] = float(dist)
            results.append(result)

        logger.debug(f"Search returned {len(results)} results")
        return results

    def save(self) -> None:
        """Persist index and metadata to disk."""
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved FAISS index ({self.index.ntotal} vectors) to {self.index_path}")

    def reset(self) -> None:
        """Clear the index and metadata."""
        self.index = faiss.IndexFlatL2(self.dimension)
        self.metadata = []
        logger.warning("FAISS index reset — all vectors cleared")

    @property
    def size(self) -> int:
        return self.index.ntotal
