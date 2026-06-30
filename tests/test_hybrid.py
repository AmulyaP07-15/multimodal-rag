"""BM25 exact-term retrieval and RRF fusion, fully runnable: BM25 is pure Python
and the dense side is faked. Proves the proper-noun catch and that fusion surfaces
what either retriever ranks high."""
from mmrag.corpus import Chunk, Retrieved
from mmrag.sparse import BM25Retriever
from mmrag.hybrid import HybridRetriever


def make_chunks():
    texts = {
        "c0": "general background about flowering plants and gardens",
        "c1": "The Minnetonka Rhododendron has petals arranged in a cup shape",
        "c2": "weather patterns across the midwestern united states",
        "c3": "a history of cathedral architecture in europe",
    }
    return {i: Chunk(id=i, modality="text", source_id=i, text=t)
            for i, t in texts.items()}


class FakeDense:
    """Returns a fixed dense ranking that favors c3 (semantic), not the lexical hit."""
    def __init__(self, chunks):
        self.order = ["c3", "c0", "c2", "c1"]
        self.chunks = chunks
    def retrieve(self, query, k):
        return [Retrieved(self.chunks[i], 1.0) for i in self.order[:k]]


def main():
    chunks = make_chunks()

    bm25 = BM25Retriever(chunks)
    hits = bm25.retrieve("Minnetonka Rhododendron petals cup shape", 4)
    assert hits[0].chunk.id == "c1", f"BM25 must rank the exact-term doc first: {hits[0].chunk.id}"

    # dense buries c1 at rank 4 (last); BM25 ranks it 1. RRF should LIFT c1 above
    # its dense position while keeping the dense top pick present. (On a tiny corpus
    # where only c1 has lexical signal, RRF balances both lists, so c1 need not be
    # #1 -- the guarantee is improvement, not dominance.)
    dense_order = ["c3", "c0", "c2", "c1"]
    hybrid = HybridRetriever(FakeDense(chunks), bm25, rrf_k=10)
    fused = hybrid.retrieve("Minnetonka Rhododendron petals cup shape", 4)
    fused_ids = [r.chunk.id for r in fused]

    assert fused_ids.index("c1") < dense_order.index("c1"), \
        f"fusion must lift the buried lexical hit: {fused_ids}"
    assert "c3" in fused_ids, "dense's top pick should still appear after fusion"
    # c1 appears at bm25 rank 0 and dense rank 3 -> deterministic RRF score
    c1_score = next(r.score for r in fused if r.chunk.id == "c1")
    assert abs(c1_score - (1 / 10 + 1 / 13)) < 1e-9, "RRF score math"

    print(f"BM25 top: c1 (exact match)")
    print(f"dense order: {dense_order}  ->  fused: {fused_ids}  (c1 lifted)")
    print("hybrid: BM25 exact-term + RRF fusion + score math OK")


if __name__ == "__main__":
    main()
