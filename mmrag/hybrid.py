"""Hybrid retriever: fuse a dense list (CLIP) and a sparse list (BM25) with
Reciprocal Rank Fusion. RRF scores by rank, not raw score, so two retrievers on
totally different scales combine cleanly: score(id) = sum 1/(rrf_k + rank) over
the lists where id appears. A fact ranked high by EITHER retriever surfaces, which
is the whole point -- they miss in opposite ways.

Exposes the same .retrieve(query, k) -> list[Retrieved] as the dense Retriever, so
the reranker and the scripts treat it identically.
"""
from .corpus import Retrieved
from .obs.trace import NoopTracer


class HybridRetriever:
    def __init__(self, dense, sparse, tracer=None, rrf_k: int = 60):
        self.dense = dense
        self.sparse = sparse
        self.rrf_k = rrf_k
        self.tracer = tracer or NoopTracer()

    def retrieve(self, query: str, k: int) -> list[Retrieved]:
        with self.tracer.span("hybrid", k=k, rrf_k=self.rrf_k) as attrs:
            dense = self.dense.retrieve(query, k)
            sparse = self.sparse.retrieve(query, k)
            fused: dict = {}                    # id -> [rrf_score, chunk]
            for lst in (dense, sparse):
                for rank, r in enumerate(lst):
                    entry = fused.setdefault(r.chunk.id, [0.0, r.chunk])
                    entry[0] += 1.0 / (self.rrf_k + rank)
            ranked = sorted(fused.values(), key=lambda v: v[0], reverse=True)[:k]
            out = [Retrieved(chunk=c, score=s) for s, c in ranked]
            attrs["n_dense"], attrs["n_sparse"], attrs["n_fused"] = \
                len(dense), len(sparse), len(out)
            return out
