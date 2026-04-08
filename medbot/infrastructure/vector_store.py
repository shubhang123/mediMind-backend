"""
Vector Store — FAISS-backed vector database for medical embeddings.
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import faiss


class VectorStore:
    """Wraps a FAISS IndexFlatIP for cosine-similarity search."""

    def __init__(self, db_path: Path | None = None):
        self.index: faiss.Index | None = None
        self._path = db_path

    # ── Persistence ──────────────────────────────────────────────

    def load(self, path: Path | None = None) -> None:
        path = path or self._path
        if path:
            index_file = path / "index.faiss"
            if index_file.exists():
                self.index = faiss.read_index(str(index_file))
                print(f"Loaded FAISS index with {self.index.ntotal} vectors")

    def save(self, path: Path | None = None) -> None:
        path = path or self._path
        if path and self.index:
            path.mkdir(exist_ok=True)
            faiss.write_index(self.index, str(path / "index.faiss"))

    # ── Core Operations ──────────────────────────────────────────

    @property
    def total(self) -> int:
        return self.index.ntotal if self.index else 0

    def add(self, embeddings: np.ndarray) -> None:
        """Add normalised embeddings to the index."""
        if len(embeddings.shape) != 2:
            raise ValueError(
                f"Embeddings must be 2D, got shape {embeddings.shape}"
            )
        if self.index is None:
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim)

        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        print(f"Added {embeddings.shape[0]} vectors to FAISS index")

    def search(
        self, query_embedding: np.ndarray, top_k: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Search for nearest neighbours. Returns (distances, indices)."""
        if self.index is None or self.index.ntotal == 0:
            return np.array([[]]), np.array([[]])

        query = query_embedding.reshape(1, -1)
        if not query.flags.c_contiguous:
            query = np.ascontiguousarray(query)
            
        faiss.normalize_L2(query)
        k = min(top_k, self.index.ntotal)
        return self.index.search(query, k)
