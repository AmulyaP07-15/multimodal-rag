import faiss
import numpy as np
from .base import VectorIndex


class PQIndex(VectorIndex):
    """Product Quantization arm. Lossy: vectors are split into m subvectors, each
    replaced by the id of its nearest centroid from a learned codebook."""
    def __init__(self, dim: int, m: int = 64, nbits: int = 8):
        assert dim % m == 0, "embed_dim must be divisible by m"
        self.dim, self.m, self.nbits = dim, m, nbits
        self._index = faiss.IndexPQ(dim, m, nbits, faiss.METRIC_INNER_PRODUCT)
        self._ids: list[str] = []

    def build(self, vectors, ids):
        v = np.ascontiguousarray(vectors.astype("float32"))
        self._index.train(v)        # learns the codebooks from the data
        self._index.add(v)
        self._ids = list(ids)

    def search(self, queries, k):
        q = np.ascontiguousarray(queries.astype("float32"))
        scores, idx = self._index.search(q, k)
        return np.array(self._ids, dtype=object)[idx], scores

    def size_bytes(self):
        return self._index.ntotal * self.m * self.nbits // 8
