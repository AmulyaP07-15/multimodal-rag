"""Rebuild a retriever from the embed-once artifacts.

build_corpus saves embeddings.npy + chunks.jsonl (same row order) + queries.jsonl.
This loads them back so any script or experiment arm can stand up a retriever
without re-embedding. The same vectors feed every index arm, which is what keeps
the compression comparison clean.
"""
import json

import numpy as np

from .corpus import Chunk
from .index.factory import make_index
from .retrieve import Retriever


def load_artifacts(out_dir: str):
    """Return (vectors, ids, chunks_by_id). Row i of vectors belongs to ids[i]."""
    vecs = np.load(f"{out_dir}/embeddings.npy")
    chunks: dict[str, Chunk] = {}
    ids: list[str] = []
    with open(f"{out_dir}/chunks.jsonl") as f:
        for line in f:
            c = Chunk(**json.loads(line))
            chunks[c.id] = c
            ids.append(c.id)
    assert len(ids) == vecs.shape[0], "chunks.jsonl rows must match embeddings rows"
    return vecs, ids, chunks


def build_retriever(vecs, ids, chunks, embedder, index_kind="flat",
                    tracer=None, **idx_kw) -> Retriever:
    index = make_index(index_kind, vecs.shape[1], **idx_kw)
    index.build(vecs, ids)
    return Retriever(index, embedder, chunks, tracer=tracer)
