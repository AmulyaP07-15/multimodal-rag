"""Verify (1) the tracer builds correct nested traces, (2) the VLM generator
formats context with ids + image blocks and filters hallucinated citations, and
(3) tracing flows through the retriever end to end. No real API, no model
download: the Anthropic client is mocked and the embedder is faked."""
import base64
import io
import json
import os
import tempfile
import types

import numpy as np
from PIL import Image

from mmrag.corpus import Chunk, Retrieved
from mmrag.obs.trace import Tracer, JSONLExporter
from mmrag.generate.api_vlm import AnthropicVLM
from mmrag.index.flat import FlatIndex
from mmrag.retrieve import Retriever


# ---- 1. tracer: nesting, durations, attrs, one trace per root ----
def test_tracer():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "traces.jsonl")
        tr = Tracer(JSONLExporter(path))
        with tr.span("root", q="hi") as attrs:
            with tr.span("child_a"):
                pass
            with tr.span("child_b"):
                pass
            attrs["done"] = True
        lines = open(path).read().strip().split("\n")
        assert len(lines) == 1, "one root => exactly one exported trace"
        trace = json.loads(lines[0])
        spans = {s["name"]: s for s in trace["spans"]}
        assert set(spans) == {"root", "child_a", "child_b"}
        assert spans["root"]["parent_id"] is None
        assert spans["child_a"]["parent_id"] == spans["root"]["span_id"]
        assert spans["child_a"]["trace_id"] == spans["root"]["trace_id"]
        assert spans["root"]["attrs"]["done"] is True
        assert all("duration_ms" in s for s in trace["spans"])
    print("tracer: nesting + attrs + single-trace export OK")


# ---- 2. generator: context formatting, image blocks, citation filtering ----
def _fake_client(reply_json: str, tin=10, tout=5):
    block = types.SimpleNamespace(type="text", text=reply_json)
    usage = types.SimpleNamespace(input_tokens=tin, output_tokens=tout)
    resp = types.SimpleNamespace(content=[block], usage=usage)
    captured = {}

    class Messages:
        def create(self, **kw):
            captured["kw"] = kw
            return resp

    client = types.SimpleNamespace(messages=Messages())
    return client, captured


def test_generator():
    with tempfile.TemporaryDirectory() as d:
        img_path = os.path.join(d, "x.jpg")
        Image.new("RGB", (8, 8), (255, 0, 0)).save(img_path, "JPEG")
        ctx = [
            Retrieved(Chunk(id="s1", modality="text", source_id="s1",
                            text="The sky is blue."), 0.9),
            Retrieved(Chunk(id="img9", modality="image", source_id="img9",
                            image_path=img_path, text="a red square"), 0.8),
        ]
        # model cites one real id and one it was never given
        reply = json.dumps({"answer": "Blue.", "cited_ids": ["s1", "ghost42"]})
        client, captured = _fake_client(reply)

        path = os.path.join(d, "gen_traces.jsonl")
        gen = AnthropicVLM(model="claude-sonnet-4-6", client=client,
                           tracer=Tracer(JSONLExporter(path)))
        ans = gen.answer("What color is the sky?", ctx)

        assert ans.text == "Blue."
        assert ans.cited_chunk_ids == ["s1"], "hallucinated id must be filtered out"

        # the request actually carried an image block and the id labels
        content = captured["kw"]["messages"][0]["content"]
        types_seen = [c["type"] for c in content]
        assert "image" in types_seen, "image chunk must produce an image block"
        joined = " ".join(c.get("text", "") for c in content)
        assert "[id=s1]" in joined and "[id=img9]" in joined

        # tokens landed in the trace
        trace = json.loads(open(path).read().strip())
        spans = {s["name"]: s for s in trace["spans"]}
        assert spans["vlm_call"]["attrs"]["tokens_in"] == 10
        assert spans["generate"]["attrs"]["n_cited"] == 1
    print("generator: id labels + image block + citation filter + token trace OK")


# ---- 3. tracing flows through the retriever ----
class FakeEmbedder:
    dim = 16
    def __init__(self, vecs, ids):
        self.lookup = {i: v for i, v in zip(ids, vecs)}
    def embed_text(self, texts):
        # return the stored vector for an exact id match, else zeros
        return np.array([self.lookup.get(texts[0], np.zeros(self.dim))], dtype="float32")
    def embed_images(self, paths):
        raise NotImplementedError


def test_retriever_tracing():
    rng = np.random.default_rng(0)
    v = rng.standard_normal((20, 16)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ids = [f"c{i}" for i in range(20)]
    chunks = {i: Chunk(id=i, modality="text", source_id=i, text=i) for i in ids}
    idx = FlatIndex(16); idx.build(v, ids)
    emb = FakeEmbedder(v, ids)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "r.jsonl")
        retr = Retriever(idx, emb, chunks, tracer=Tracer(JSONLExporter(path)))
        hits = retr.retrieve("c3", k=5)        # query text == an id the fake embeds
        assert hits[0].chunk.id == "c3"
        trace = json.loads(open(path).read().strip())
        names = {s["name"] for s in trace["spans"]}
        assert {"retrieve", "embed_query", "index_search"} <= names
        root = [s for s in trace["spans"] if s["parent_id"] is None][0]
        assert root["name"] == "retrieve" and root["attrs"]["n_hits"] == 5
    print("retriever: spans nested under retrieve, n_hits recorded OK")


if __name__ == "__main__":
    test_tracer()
    test_generator()
    test_retriever_tracing()
    print("all observability + generation checks pass")
