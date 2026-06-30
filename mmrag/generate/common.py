"""Shared bits for text-LLM generators (Groq now, Gemini later). Keeping the
system prompt, context formatting, and answer parsing here means each new
provider is just a thin client wrapper."""
import json
import re

from .base import Answer

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

SYSTEM = (
    "You answer questions using ONLY the provided context items, each labeled "
    "with an id like [id=XYZ]. Output a JSON object with EXACTLY two keys and no "
    "others: \"answer\" (a string) and \"cited_ids\" (an array of the [id=...] "
    "values you actually used). Do not invent keys like status or message. "
    "Cite every id whose fact you relied on; if the context lacks the answer, set "
    "answer to say so and cited_ids to []. "
    'Example: {"answer": "Yes, both exist in Sri Lanka.", "cited_ids": ["abc_8", "abc_9"]}'
)


def format_context_text(query: str, context) -> str:
    lines = [f"Question: {query}", "", "Context items:"]
    for r in context:
        c = r.chunk
        if c.modality == "text":
            lines.append(f"[id={c.id}] {c.text}")
        else:
            lines.append(f"[id={c.id}] image. caption: {c.text or '(no caption)'}")
    lines += ["", 'Answer as JSON: {"answer": "...", "cited_ids": [...]}']
    return "\n".join(lines)


def extract_json_obj(text: str) -> dict:
    """Pull a JSON object out of a model reply, tolerating reasoning models that
    emit a <think>...</think> block first and any prose around the JSON. Returns
    {} if nothing parses. Shared by the generator and the judge."""
    raw = _THINK.sub("", text or "").strip()
    if "{" in raw and "}" in raw:
        raw = raw[raw.find("{"): raw.rfind("}") + 1]
    try:
        return coerce_keys(json.loads(raw))
    except Exception:
        return {}


def parse_answer(text: str, valid_ids: set) -> Answer:
    j = extract_json_obj(text)
    if not j:
        return Answer(text=(text or "").strip(), cited_chunk_ids=[])
    cited = [str(i) for i in j.get("cited_ids", []) if str(i) in valid_ids]
    return Answer(text=str(j.get("answer", "")).strip(), cited_chunk_ids=cited)


def coerce_keys(j: dict) -> dict:
    """Map common stray shapes back to our schema, so a model that returns the
    right info under wrong keys still parses."""
    if "answer" not in j:
        for alt in ("response", "message", "text", "result"):
            if alt in j:
                j["answer"] = j[alt]
                break
    if "cited_ids" not in j:
        for alt in ("citations", "cited", "ids", "sources"):
            if alt in j:
                j["cited_ids"] = j[alt]
                break
    return j
