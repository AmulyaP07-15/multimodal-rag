"""LLM-as-judge on Groq. Scores faithfulness, correctness, and citation support on
a 1-5 rubric, normalized to 0-1. Mirrors GroqGenerator (lazy client from
GROQ_API_KEY, json_object output, tracer spans) and reuses coerce_keys so an
off-schema reply still parses. The deterministic metrics (recall@k, citation
precision/recall vs gold sources) are filled by the harness, not here.

Default judge model differs from the usual generator model on purpose: grading an
answer with the same model that wrote it is self-biased.
"""
from ..generate.common import extract_json_obj
from ..obs.trace import NoopTracer
from .judge import Judge, Scores

JUDGE_SYSTEM = (
    "You are a strict grader. You are given a question, an AI answer, the retrieved "
    "context items (each labeled [id=...]), the ids the answer cited, and a "
    "reference answer. Score three things as integers 1-5. "
    "faithfulness: is every claim in the answer supported by the context items "
    "(5 = fully grounded, 1 = fabricated). "
    "correctness: does the answer match the reference answer in meaning "
    "(5 = matches, 1 = wrong). "
    "citation_accuracy: do the cited items actually support the answer's claims "
    "(5 = cited items support every claim, 1 = citations missing or irrelevant). "
    "Output ONLY a JSON object with exactly these keys: "
    '"faithfulness", "correctness", "citation_accuracy" (integers 1-5), '
    'and "reason" (one short sentence).'
)


def _norm(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return 0.0
    x = max(1.0, min(5.0, x))
    return (x - 1.0) / 4.0


def _build_user(query, answer, context, gold) -> str:
    lines = [f"Question: {query}", "", "Context items:"]
    for r in context:
        c = r.chunk
        body = c.text if c.modality == "text" else f"(image) caption: {c.text or ''}"
        lines.append(f"[id={c.id}] {body}")
    lines += [
        "",
        f"AI answer: {answer.text}",
        f"Cited ids: {answer.cited_chunk_ids or '(none)'}",
        f"Reference answer: {gold or '(none provided)'}",
        "",
        'Grade now as JSON: {"faithfulness": n, "correctness": n, '
        '"citation_accuracy": n, "reason": "..."}',
    ]
    return "\n".join(lines)


class GroqJudge(Judge):
    def __init__(self, model="qwen/qwen3-32b", client=None, max_tokens=512,
                 tracer=None):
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

    def score(self, query, answer, context, gold=None) -> Scores:
        with self.tracer.span("judge", model=self.model) as attrs:
            user = _build_user(query, answer, context, gold)
            with self.tracer.span("judge_call") as call:
                # No strict json_object mode: reasoning judges (qwen3, r1) emit a
                # <think> block that strict mode rejects. We let them think, then
                # strip it and extract the JSON ourselves.
                resp = self.client.chat.completions.create(
                    model=self.model, max_tokens=self.max_tokens, temperature=0,
                    messages=[{"role": "system", "content": JUDGE_SYSTEM},
                              {"role": "user", "content": user}],
                )
                text = resp.choices[0].message.content
                u = getattr(resp, "usage", None)
                if u is not None:
                    call["tokens_in"] = getattr(u, "prompt_tokens", None)
                    call["tokens_out"] = getattr(u, "completion_tokens", None)
            j = extract_json_obj(text)
            s = Scores(
                faithfulness=_norm(j.get("faithfulness")),
                correctness=_norm(j.get("correctness")),
                citation_accuracy=_norm(j.get("citation_accuracy")),
            )
            attrs["faithfulness"] = round(s.faithfulness, 2)
            attrs["correctness"] = round(s.correctness, 2)
            return s
