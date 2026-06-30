"""Verify load_artifacts + build_retriever rebuild a working retriever from saved
files, using fake artifacts and a fake embedder. No model, no API key. This is the
load/retrieve path that answer_one.py and the experiment runner both rely on."""
import json
import os
import tempfile
from dataclasses import asdict

import numpy as np

from mmrag.corpus import Chunk
from mmrag.pipeline import load_artifacts, build_retriever


class FakeEmbedder:
    dim = 16
    def __init__(self, vecs, ids):
        self.m = {i: v for i, v in zip(ids, vecs)}
    def embed_text(self, texts):
        return np.array([self.m.get(texts[0], np.zeros(16))], dtype="float32")
    def embed_images(self, paths):
        raise NotImplementedError


def main():
    rng = np.random.default_rng(1)
    v = rng.standard_normal((12, 16)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ids = [f"c{i}" for i in range(12)]
    chunks = {i: Chunk(id=i, modality="text", source_id=i, text=f"fact {i}") for i in ids}

    with tempfile.TemporaryDirectory() as d:
        np.save(os.path.join(d, "embeddings.npy"), v)
        with open(os.path.join(d, "chunks.jsonl"), "w") as f:
            for i in ids:                       # same row order as embeddings
                f.write(json.dumps(asdict(chunks[i])) + "\n")

        vecs, loaded_ids, loaded_chunks = load_artifacts(d)
        assert vecs.shape == (12, 16)
        assert loaded_ids == ids, "row order must round-trip"
        assert loaded_chunks["c5"].text == "fact c5"

        retr = build_retriever(vecs, loaded_ids, loaded_chunks,
                               FakeEmbedder(v, ids), index_kind="flat")
        hits = retr.retrieve("c7", k=3)         # query text matches an id the fake embeds
        assert hits[0].chunk.id == "c7", "self-query should return its own chunk first"
        assert len(hits) == 3

    print("pipeline: artifacts round-trip + retriever rebuild + retrieve OK")


if __name__ == "__main__":
    main()
