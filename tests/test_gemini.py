"""Gemini vision generator: builds real image parts (not just captions), labels
context ids, filters hallucinated citations, records tokens. Mock client, no key,
no network."""
import io
import json
import os
import tempfile
import types as pytypes

from PIL import Image

from mmrag.corpus import Chunk, Retrieved
from mmrag.generate.gemini_vlm import GeminiVLM
from mmrag.obs.trace import JSONLExporter, Tracer


def fake_client(reply_json, tin=40, tout=11):
    resp = pytypes.SimpleNamespace(
        text=reply_json,
        usage_metadata=pytypes.SimpleNamespace(
            prompt_token_count=tin, candidates_token_count=tout))
    captured = {}

    class Models:
        def generate_content(self, **kw):
            captured["kw"] = kw
            return resp

    return pytypes.SimpleNamespace(models=Models()), captured


def main():
    with tempfile.TemporaryDirectory() as d:
        img = os.path.join(d, "x.jpg")
        Image.new("RGB", (8, 8), (0, 128, 255)).save(img, "JPEG")
        ctx = [
            Retrieved(Chunk(id="t1", modality="text", source_id="t1",
                            text="A blue square."), 0.9),
            Retrieved(Chunk(id="i9", modality="image", source_id="i9",
                            image_path=img, text="a blue square"), 0.8),
        ]
        reply = json.dumps({"answer": "Blue.", "cited_ids": ["i9", "ghost"]})
        client, captured = fake_client(reply)

        path = os.path.join(d, "g.jsonl")
        gen = GeminiVLM(model="gemini-2.0-flash", client=client,
                        tracer=Tracer(JSONLExporter(path)))
        ans = gen.answer("What colour is the square?", ctx)

        assert ans.text == "Blue."
        assert ans.cited_chunk_ids == ["i9"], "hallucinated id must drop"

        parts = captured["kw"]["contents"]
        # at least one part carries raw image bytes (inline_data), proving vision
        has_image = any(getattr(p, "inline_data", None) is not None for p in parts)
        assert has_image, "image chunk must be sent as pixels, not just caption"

        trace = json.loads(open(path).read().strip())
        spans = {s["name"]: s for s in trace["spans"]}
        assert spans["vlm_call"]["attrs"]["tokens_in"] == 40
        assert spans["generate"]["attrs"]["n_images_sent"] == 1
    print("gemini: image bytes sent + id labels + citation filter + token trace OK")


if __name__ == "__main__":
    main()
