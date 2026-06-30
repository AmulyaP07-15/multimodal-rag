from .corpus import Chunk, Retrieved
from .index.base import VectorIndex
from .embeddings.base import Embedder
from .obs.trace import NoopTracer


class Retriever:
    """Embed the query into the shared space, search the index, hydrate metadata.
    Identical for every index arm; only the injected index differs."""
    def __init__(self, index: VectorIndex, embedder: Embedder,
                 chunks: dict[str, Chunk], tracer=None):
        self.index, self.embedder, self.chunks = index, embedder, chunks
        self.tracer = tracer or NoopTracer()

    def retrieve(self, query: str, k: int) -> list[Retrieved]:
        with self.tracer.span("retrieve", k=k, corpus=len(self.chunks)) as attrs:
            with self.tracer.span("embed_query"):
                qv = self.embedder.embed_text([query])       # (1, dim), normalized
            with self.tracer.span("index_search"):
                ids, scores = self.index.search(qv, k)
            out = [
                Retrieved(chunk=self.chunks[cid], score=float(s))
                for cid, s in zip(ids[0], scores[0])
            ]
            attrs["n_hits"] = len(out)
            return out
