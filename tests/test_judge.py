"""GroqJudge: prompt carries answer/gold/context, scores parse and normalize
1-5 -> 0-1, tokens land in the trace. Mock client, no key, no network. Also
checks the Scores dataclass took the new deterministic fields."""
import json
import os
import tempfile
import types

from mmrag.corpus import Chunk, Retrieved
from mmrag.eval.groq_judge import GroqJudge, _norm
from mmrag.eval.judge import Scores
from mmrag.generate.base import Answer
from mmrag.obs.trace import JSONLExporter, Tracer


def fake_client(reply_json, tin=30, tout=12):
    msg = types.SimpleNamespace(content=reply_json)
    choice = types.SimpleNamespace(message=msg)
    usage = types.SimpleNamespace(prompt_tokens=tin, completion_tokens=tout)
    resp = types.SimpleNamespace(choices=[choice], usage=usage)
    captured = {}

    class Completions:
        def create(self, **kw):
            captured["kw"] = kw
            return resp

    return types.SimpleNamespace(chat=types.SimpleNamespace(completions=Completions())), captured


def main():
    # normalization sanity: 5->1.0, 3->0.5, 1->0.0, junk->0.0
    assert _norm(5) == 1.0 and _norm(3) == 0.5 and _norm(1) == 0.0 and _norm("x") == 0.0

    ctx = [Retrieved(Chunk(id="s1", modality="text", source_id="s1",
                           text="Sri Lanka has an LDS branch since 1978."), 0.9)]
    ans = Answer(text="Yes, both exist in Sri Lanka.", cited_chunk_ids=["s1"])
    reply = json.dumps({"faithfulness": 5, "correctness": 4,
                        "citation_accuracy": 5, "reason": "supported"})
    client, captured = fake_client(reply)

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "j.jsonl")
        judge = GroqJudge(model="qwen/qwen3-32b", client=client,
                          tracer=Tracer(JSONLExporter(path)))
        sc = judge.score("Are both in Sri Lanka?", ans, ctx, gold="Yes")

        assert sc.faithfulness == 1.0
        assert sc.correctness == 0.75
        assert sc.citation_accuracy == 1.0

        user = captured["kw"]["messages"][1]["content"]
        assert "AI answer: Yes, both exist" in user
        assert "Reference answer: Yes" in user
        assert "[id=s1]" in user

        trace = json.loads(open(path).read().strip())
        spans = {s["name"]: s for s in trace["spans"]}
        assert spans["judge_call"]["attrs"]["tokens_in"] == 30

    # reasoning-model reply: <think> block before the JSON must still parse
    think_reply = ('<think>The answer matches the reference and is grounded.</think>\n'
                   '{"faithfulness": 4, "correctness": 5, "citation_accuracy": 4}')
    client2, _ = fake_client(think_reply)
    judge2 = GroqJudge(model="qwen/qwen3-32b", client=client2)
    sc2 = judge2.score("q", ans, ctx, gold="Yes")
    assert sc2.correctness == 1.0 and sc2.faithfulness == 0.75, "think-block must be stripped"

    # deterministic fields exist with defaults and accept values
    s2 = Scores(faithfulness=1.0, correctness=1.0, citation_accuracy=1.0,
                recall_at_k=0.5, citation_precision=1.0, citation_recall=0.5)
    assert s2.citation_precision == 1.0 and s2.recall_at_k == 0.5
    print("judge: normalize + prompt fields + score parse + token trace + Scores OK")


if __name__ == "__main__":
    main()
