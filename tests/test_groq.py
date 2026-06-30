"""Groq generator: context formatting, citation filtering, token capture, via a
mock client. No key, no network."""
import json
import os
import tempfile
import types

from mmrag.corpus import Chunk, Retrieved
from mmrag.generate.groq_llm import GroqGenerator
from mmrag.obs.trace import JSONLExporter, Tracer


def fake_client(reply_json, tin=20, tout=8):
    msg = types.SimpleNamespace(content=reply_json)
    choice = types.SimpleNamespace(message=msg)
    usage = types.SimpleNamespace(prompt_tokens=tin, completion_tokens=tout)
    resp = types.SimpleNamespace(choices=[choice], usage=usage)
    captured = {}

    class Completions:
        def create(self, **kw):
            captured["kw"] = kw
            return resp

    chat = types.SimpleNamespace(completions=Completions())
    return types.SimpleNamespace(chat=chat), captured


def main():
    ctx = [
        Retrieved(Chunk(id="s1", modality="text", source_id="s1",
                        text="Sri Lanka has an LDS branch."), 0.9),
        Retrieved(Chunk(id="s2", modality="text", source_id="s2",
                        text="The cathedral is in Colombo."), 0.8),
    ]
    reply = json.dumps({"answer": "Yes.", "cited_ids": ["s1", "s2", "nope"]})
    client, captured = fake_client(reply)

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.jsonl")
        gen = GroqGenerator(model="llama-3.3-70b-versatile", client=client,
                            tracer=Tracer(JSONLExporter(path)))
        ans = gen.answer("Are both in Sri Lanka?", ctx)

        assert ans.text == "Yes."
        assert ans.cited_chunk_ids == ["s1", "s2"], "hallucinated id must drop"

        user = captured["kw"]["messages"][1]["content"]
        assert "[id=s1]" in user and "[id=s2]" in user

        trace = json.loads(open(path).read().strip())
        spans = {s["name"]: s for s in trace["spans"]}
        assert spans["llm_call"]["attrs"]["tokens_in"] == 20
        assert spans["generate"]["attrs"]["n_cited"] == 2
    print("groq: context ids + citation filter + token trace OK")


if __name__ == "__main__":
    main()
