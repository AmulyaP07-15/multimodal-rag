"""BM25 sparse retriever over the text of each chunk. Lexical, exact-term matching:
catches the rare proper nouns dense CLIP embeddings blur, and is unaffected by
CLIP's 77-token truncation. Same .retrieve(query, k) -> list[Retrieved] interface
as the dense Retriever, so it composes into the hybrid the same way.
"""
import re

import numpy as np

from .corpus import Retrieved
from .obs.trace import NoopTracer

_TOK = re.compile(r"\w+")


def _tok(s: str):
    return _TOK.findall((s or "").lower())


class BM25Retriever:
    def __init__(self, chunks: dict, tracer=None):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.ids = list(chunks.keys())
        corpus = [_tok(self._text(chunks[i])) for i in self.ids]
        self.bm25 = BM25Okapi(corpus)
        self.tracer = tracer or NoopTracer()

    def _text(self, c):
        return c.text if c.text else "(image)"     # caption fallback for images

    def retrieve(self, query: str, k: int) -> list[Retrieved]:
        with self.tracer.span("bm25", corpus=len(self.ids)) as attrs:
            scores = self.bm25.get_scores(_tok(query))
            k = min(k, len(self.ids))
            top = np.argpartition(-scores, k - 1)[:k]
            top = top[np.argsort(-scores[top])]
            out = [Retrieved(self.chunks[self.ids[i]], float(scores[i])) for i in top]
            attrs["n_hits"] = len(out)
            return out
