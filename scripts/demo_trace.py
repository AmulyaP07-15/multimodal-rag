"""Show the console trace tree for one query, using fake components so it runs with
no model or API key. This is what a real run prints per query, just with real
durations, tokens, and retrieved/cited ids."""
import types
import numpy as np
from mmrag.corpus import Chunk, Retrieved
from mmrag.obs.trace import Tracer, ConsoleExporter
from mmrag.generate.api_vlm import AnthropicVLM
from mmrag.index.flat import FlatIndex
from mmrag.retrieve import Retriever


class FakeEmbedder:
    dim = 16
    def __init__(self, v, ids): self.m = dict(zip(ids, v))
    def embed_text(self, t): return np.array([self.m.get(t[0], np.zeros(16))], "float32")
    def embed_images(self, p): raise NotImplementedError


def fake_client():
    import json
    block = types.SimpleNamespace(type="text",
        text=json.dumps({"answer": "It is blue.", "cited_ids": ["c3"]}))
    resp = types.SimpleNamespace(content=[block],
        usage=types.SimpleNamespace(input_tokens=842, output_tokens=17))
    msgs = types.SimpleNamespace(create=lambda **k: resp)
    return types.SimpleNamespace(messages=msgs)


def main():
    rng = np.random.default_rng(0)
    v = rng.standard_normal((500, 16)).astype("float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ids = [f"c{i}" for i in range(500)]
    chunks = {i: Chunk(id=i, modality="text", source_id=i, text=f"fact {i}") for i in ids}

    tracer = Tracer(ConsoleExporter())
    idx = FlatIndex(16); idx.build(v, ids)
    retr = Retriever(idx, FakeEmbedder(v, ids), chunks, tracer=tracer)
    gen = AnthropicVLM(client=fake_client(), tracer=tracer)

    with tracer.span("answer_query", query="what color is c3?"):
        hits = retr.retrieve("c3", k=8)
        ans = gen.answer("what color is c3?", hits)
    print(f"\nanswer: {ans.text}   cited: {ans.cited_chunk_ids}")


if __name__ == "__main__":
    main()
