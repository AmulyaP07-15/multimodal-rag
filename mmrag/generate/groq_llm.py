"""Groq generator (free tier, text-only). Same Generator interface as the others;
a Gemini adapter drops in beside this by reusing common.py and swapping the client.

Key from GROQ_API_KEY (env), never in code. Image chunks degrade to their caption
text, since Groq's free models are text-only.
"""
from ..obs.trace import NoopTracer
from .base import Answer, Generator
from .common import SYSTEM, format_context_text, parse_answer


class GroqGenerator(Generator):
    def __init__(self, model="llama-3.3-70b-versatile", client=None,
                 max_tokens=1024, tracer=None):
        self.model = model
        self._client = client
        self.max_tokens = max_tokens
        self.tracer = tracer or NoopTracer()

    @property
    def client(self):
        if self._client is None:
            from groq import Groq
            self._client = Groq()          # GROQ_API_KEY from env
        return self._client

    def answer(self, query: str, context) -> Answer:
        valid_ids = {r.chunk.id for r in context}
        with self.tracer.span("generate", model=self.model,
                              n_context=len(context)) as attrs:
            user = format_context_text(query, context)
            with self.tracer.span("llm_call") as call:
                resp = self.client.chat.completions.create(
                    model=self.model, max_tokens=self.max_tokens, temperature=0,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": user}],
                )
                text = resp.choices[0].message.content
                u = getattr(resp, "usage", None)
                if u is not None:
                    call["tokens_in"] = getattr(u, "prompt_tokens", None)
                    call["tokens_out"] = getattr(u, "completion_tokens", None)
            ans = parse_answer(text, valid_ids)
            attrs["n_cited"] = len(ans.cited_chunk_ids)
            return ans
