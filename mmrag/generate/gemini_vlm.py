"""Gemini vision generator. Same Generator interface as Groq and Anthropic, so it
drops in with no pipeline change. Unlike the Groq text models, this one sees the
images, so image chunks are sent as real pixels, not just captions.

Key from GEMINI_API_KEY (env), never in code. Reuses the shared system prompt and
the JSON extraction so off-schema or reasoning-style replies still parse.
"""
import base64

from ..corpus import Retrieved
from ..obs.trace import NoopTracer
from .base import Answer, Generator
from .common import SYSTEM, extract_json_obj


class GeminiVLM(Generator):
    def __init__(self, model="gemini-2.0-flash", client=None, max_images=4,
                 max_tokens=1024, tracer=None):
        self.model = model
        self._client = client
        self.max_images = max_images
        self.max_tokens = max_tokens
        self.tracer = tracer or NoopTracer()

    @property
    def client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client()      # GEMINI_API_KEY from env
        return self._client

    def _parts(self, query, context):
        """Build Gemini content parts: labeled text plus real image bytes."""
        from google.genai import types
        parts = [types.Part.from_text(text=f"{SYSTEM}\n\nQuestion: {query}\n\nContext items:")]
        n_img = 0
        for r in context:
            c = r.chunk
            if c.modality == "text":
                parts.append(types.Part.from_text(text=f"[id={c.id}] {c.text}"))
            else:
                cap = c.text or "(no caption)"
                parts.append(types.Part.from_text(text=f"[id={c.id}] image. caption: {cap}"))
                if n_img < self.max_images and c.image_path:
                    with open(c.image_path, "rb") as f:
                        parts.append(types.Part.from_bytes(
                            data=f.read(), mime_type="image/jpeg"))
                    n_img += 1
        parts.append(types.Part.from_text(
            text='Answer as JSON: {"answer": "...", "cited_ids": [...]}'))
        return parts, n_img

    def answer(self, query: str, context) -> Answer:
        valid_ids = {r.chunk.id for r in context}
        with self.tracer.span("generate", model=self.model,
                              n_context=len(context)) as attrs:
            parts, n_img = self._parts(query, context)
            attrs["n_images_sent"] = n_img
            with self.tracer.span("vlm_call") as call:
                resp = self.client.models.generate_content(
                    model=self.model, contents=parts)
                text = resp.text or ""
                u = getattr(resp, "usage_metadata", None)
                if u is not None:
                    call["tokens_in"] = getattr(u, "prompt_token_count", None)
                    call["tokens_out"] = getattr(u, "candidates_token_count", None)
            j = extract_json_obj(text)
            cited = [str(i) for i in j.get("cited_ids", []) if str(i) in valid_ids]
            ans = Answer(text=str(j.get("answer", "")).strip(), cited_chunk_ids=cited)
            attrs["n_cited"] = len(ans.cited_chunk_ids)
            return ans
