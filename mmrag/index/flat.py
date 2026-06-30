import faiss
import numpy as np
from .base import VectorIndex


class FlatIndex(VectorIndex):
    """Full-precision baseline. Exact inner-product search, no loss."""
    def __init__(self, dim: int):
        self.dim = dim
        self._index = faiss.IndexFlatIP(dim)
        self._ids: list[str] = []

    def build(self, vectors, ids):
        v = np.ascontiguousarray(vectors.astype("float32"))
        self._index.reset()
        self._index.add(v)
        self._ids = list(ids)

    def search(self, queries, k):
        q = np.ascontiguousarray(queries.astype("float32"))
        scores, idx = self._index.search(q, k)
        return np.array(self._ids, dtype=object)[idx], scores

    def size_bytes(self):
        return self._index.ntotal * self.dim * 4  # float32
