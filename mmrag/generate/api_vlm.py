"""Anthropic vision model as the grounded generator.

Takes the query plus retrieved text and images, asks the model to answer using
ONLY those items and to report which item ids it used, and returns
Answer(text, cited_chunk_ids). Cited ids are filtered to ids that were actually
retrieved, so the model cannot cite a source it was not given.

The API key is read from ANTHROPIC_API_KEY by the SDK; it is never passed in code.
Not exercised in this container (needs your key); the prompt-building and
response-parsing are unit-tested through a mock client.
"""
import base64
import json

from ..corpus import Retrieved
from ..obs.trace import NoopTracer
from .base import Answer, Generator

SYSTEM = (
    "You answer questions using ONLY the provided context items. Each item is "
    "labeled with an id like [id=XYZ]. Ground every claim in those items. If the "
    "context does not contain the answer, say that it does not. Respond with ONLY "
    'a JSON object: {"answer": "<answer>", "cited_ids": ["<ids you used>"]}. '
    "No markdown fences, no text outside the JSON."
)


def _image_block(path: str) -> dict:
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return {"type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def _concat_text(resp) -> str:
    return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")


def _parse(text: str, valid_ids: set) -> Answer:
    raw = text.strip()
    if "{" in raw and "}" in raw:
        raw = raw[raw.find("{"): raw.rfind("}") + 1]
    try:
        j = json.loads(raw)
    except Exception:
        return Answer(text=text.strip(), cited_chunk_ids=[])
    cited = [str(i) for i in j.get("cited_ids", []) if str(i) in valid_ids]
    return Answer(text=str(j.get("answer", "")).strip(), cited_chunk_ids=cited)


class AnthropicVLM(Generator):
    def __init__(self, model="claude-sonnet-4-6", client=None, max_images=4,
                 max_tokens=1024, tracer=None):
        self.model = model
        self._client = client
        self.max_images = max_images
        self.max_tokens = max_tokens
        self.tracer = tracer or NoopTracer()

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()   # ANTHROPIC_API_KEY from env
        return self._client

    def _build_content(self, query: str, context: list[Retrieved]) -> list[dict]:
        content = [{"type": "text", "text": f"Question: {query}\n\nContext items:"}]
        n_img = 0
        for r in context:
            c = r.chunk
            if c.modality == "text":
                content.append({"type": "text", "text": f"[id={c.id}] {c.text}"})
            else:
                cap = c.text or "(no caption)"
                content.append({"type": "text",
                                "text": f"[id={c.id}] image. caption: {cap}"})
                if n_img < self.max_images:
                    content.append(_image_block(c.image_path))
                    n_img += 1
        content.append({"type": "text",
                        "text": 'Now answer as JSON: {"answer": "...", "cited_ids": [...]}'})
        return content

    def answer(self, query: str, context: list[Retrieved]) -> Answer:
        valid_ids = {r.chunk.id for r in context}
        with self.tracer.span("generate", model=self.model,
                              n_context=len(context)) as attrs:
            content = self._build_content(query, context)
            with self.tracer.span("vlm_call") as call:
                resp = self.client.messages.create(
                    model=self.model, max_tokens=self.max_tokens,
                    system=SYSTEM, messages=[{"role": "user", "content": content}],
                )
                text = _concat_text(resp)
                u = getattr(resp, "usage", None)
                if u is not None:
                    call["tokens_in"] = getattr(u, "input_tokens", None)
                    call["tokens_out"] = getattr(u, "output_tokens", None)
            ans = _parse(text, valid_ids)
            attrs["n_cited"] = len(ans.cited_chunk_ids)
            return ans
