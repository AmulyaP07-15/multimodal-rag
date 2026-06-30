"""TurboQuant index (MSE variant), the project's compression novelty.

Faithful to Zandieh et al. 2025 (arXiv:2504.19874): randomly rotate each vector,
which makes the coordinates near-independent with a known distribution, then apply
an optimal per-coordinate scalar quantizer. It is DATA-FREE: the quantizer levels
come from the distribution the rotation induces, not from the database, so unlike
PQ there is no codebook training and indexing is near-instant.

For unit vectors, each rotated coordinate has variance 1/d (it is a coordinate of
a random point on the sphere), so we quantize with Lloyd-Max levels optimal for
N(0, 1/d) -- computed once from the assumed distribution, never from the data.
Rotation preserves inner products, so search rotates the query and scores against
dequantized codes.

NOT implemented (so nothing is overclaimed): the paper's second stage, a 1-bit
QJL transform on the residual that removes the small inner-product bias of the
MSE quantizer. This is the MSE core, which is what drives the recall result.
"""
import numpy as np

from .base import VectorIndex


def _gaussian_levels(n_levels: int, seed: int = 0) -> np.ndarray:
    """Lloyd-Max optimal reconstruction levels for a standard normal, found by 1-D
    Lloyd iteration on samples from N(0,1). Data-free: depends only on the assumed
    distribution. Returns sorted levels (n_levels,)."""
    rng = np.random.default_rng(seed)
    s = rng.standard_normal(200_000)
    # init levels at quantiles so iteration is stable
    levels = np.quantile(s, (np.arange(n_levels) + 0.5) / n_levels)
    for _ in range(50):
        bounds = (levels[:-1] + levels[1:]) / 2.0
        idx = np.searchsorted(bounds, s)
        new = np.array([s[idx == k].mean() if np.any(idx == k) else levels[k]
                        for k in range(n_levels)])
        if np.allclose(new, levels, atol=1e-6):
            levels = new
            break
        levels = new
    return np.sort(levels)


class TurboQuantIndex(VectorIndex):
    def __init__(self, dim: int, bits: int = 4, seed: int = 0):
        assert 1 <= bits <= 8, "store codes in uint8; bits in [1,8]"
        self.dim, self.bits, self.seed = dim, bits, seed
        n_levels = 2 ** bits
        # fixed random rotation (data-oblivious)
        rng = np.random.default_rng(seed)
        a = rng.standard_normal((dim, dim))
        q, r = np.linalg.qr(a)
        self.R = (q * np.sign(np.diag(r))).astype("float32")   # orthogonal d x d
        self.sigma = 1.0 / np.sqrt(dim)                        # coord std for unit vecs
        self.levels = (_gaussian_levels(n_levels, seed) * self.sigma).astype("float32")
        self._bounds = ((self.levels[:-1] + self.levels[1:]) / 2.0).astype("float32")
        self._codes = None
        self._ids: list[str] = []

    def build(self, vectors, ids):
        v = np.ascontiguousarray(vectors.astype("float32"))
        v = v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-8, None)  # unit norm
        y = v @ self.R                                  # rotate
        self._codes = np.searchsorted(self._bounds, y).astype("uint8")  # (N, d) codes
        self._ids = list(ids)

    def search(self, queries, k):
        q = np.ascontiguousarray(queries.astype("float32"))
        yq = q @ self.R                                 # rotate query (IP-preserving)
        approx = self.levels[self._codes]               # dequantize codes -> (N, d)
        scores = approx @ yq.T                          # (N, Q) inner products
        scores = scores.T                               # (Q, N)
        k = min(k, scores.shape[1])
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
        idx = np.take_along_axis(part, order, axis=1)
        out_scores = np.take_along_axis(scores, idx, axis=1)
        id_arr = np.array(self._ids, dtype=object)[idx]
        return id_arr, out_scores.astype("float32")

    def size_bytes(self):
        # packed footprint: bits per coordinate (what you store on disk / ship).
        # Codes are held as uint8 in RAM for speed but pack to `bits` bits.
        n = 0 if self._codes is None else self._codes.shape[0]
        return n * self.dim * self.bits // 8
