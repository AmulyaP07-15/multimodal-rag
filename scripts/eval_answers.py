"""End-to-end answer-quality eval over a sample of questions.

For each sampled question: retrieve -> generate (Groq) -> judge (Groq). The judge
gives faithfulness / correctness / citation_accuracy (LLM); the harness adds
recall@k and citation precision/recall deterministically from gold source ids.
Writes per-item results and prints aggregate means.

  export GROQ_API_KEY=...
  PYTHONPATH=. python scripts/eval_answers.py --n 25 --k 8

Each question costs 1 generate + 1 judge call. Keep --n modest on the free tier;
--sleep adds a pause between questions if you hit rate limits.
"""
import argparse
import json
import random
import time
from dataclasses import asdict

from mmrag.config import Config
from mmrag.embeddings.clip_embedder import ClipEmbedder
from mmrag.eval.groq_judge import GroqJudge
from mmrag.generate.factory import make_generator
from mmrag.obs.trace import Tracer, JSONLExporter
from mmrag.pipeline import build_retriever, load_artifacts


def _safe_call(fn, retries=2, base=5.0):
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as e:
            if "rate" in str(e).lower() and attempt < retries:
                time.sleep(base * (attempt + 1))
                continue
            raise


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--provider", default="groq", choices=["groq", "gemini", "anthropic"])
    ap.add_argument("--gen-model", default=None)
    ap.add_argument("--judge-model", default="qwen/qwen3-32b")
    ap.add_argument("--out", default="./artifacts")
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--hybrid", action="store_true", help="fuse dense + BM25 (RRF)")
    ap.add_argument("--retrieve-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = Config()

    vecs, ids, chunks = load_artifacts(args.out)
    id_set = set(ids)
    queries = [json.loads(l) for l in open(f"{args.out}/queries.jsonl")]
    answerable = [q for q in queries if set(q["gold_source_ids"]) & id_set]
    random.Random(args.seed).shuffle(answerable)
    sample = answerable[:args.n]
    print(f"evaluating {len(sample)} of {len(answerable)} answerable questions\n")

    tracer = Tracer(JSONLExporter(f"{args.out}/eval_traces.jsonl"))
    emb = ClipEmbedder(cfg.clip_model, cfg.clip_pretrained, device=cfg.device)
    retr = build_retriever(vecs, ids, chunks, emb, tracer=tracer)
    gen = make_generator(args.provider, args.gen_model, tracer)
    judge = GroqJudge(model=args.judge_model, tracer=tracer)

    reranker = None
    if args.rerank:
        from mmrag.rerank import CrossEncoderReranker
        reranker = CrossEncoderReranker(device=cfg.device, tracer=tracer)
        print(f"reranking: retrieve {args.retrieve_k} -> top {args.k}\n")

    source = retr
    if args.hybrid:
        from mmrag.sparse import BM25Retriever
        from mmrag.hybrid import HybridRetriever
        source = HybridRetriever(retr, BM25Retriever(chunks), tracer=tracer, rrf_k=60)
        print("hybrid retrieval: dense (CLIP) + sparse (BM25) fused with RRF\n")

    rows = []
    with open(f"{args.out}/eval_results.jsonl", "w") as out:
        for i, q in enumerate(sample, 1):
            gold_here = set(q["gold_source_ids"]) & id_set
            with tracer.span("eval_item", qid=q["id"]):
                if reranker:
                    cands = source.retrieve(q["question"], args.retrieve_k)
                    hits = reranker.rerank(q["question"], cands, args.k)
                else:
                    hits = source.retrieve(q["question"], args.k)
                ans = _safe_call(lambda: gen.answer(q["question"], hits))
                gold_ans = "; ".join(q.get("answers", []))
                sc = _safe_call(lambda: judge.score(q["question"], ans, hits, gold_ans))

            got = {h.chunk.source_id for h in hits}
            cited = set(ans.cited_chunk_ids)
            sc.recall_at_k = len(got & gold_here) / len(gold_here)
            sc.citation_precision = len(cited & gold_here) / len(cited) if cited else None
            sc.citation_recall = len(cited & gold_here) / len(gold_here) if gold_here else None

            row = {"qid": q["id"], "question": q["question"],
                   "answer": ans.text, "cited": sorted(cited), **asdict(sc)}
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            print(f"[{i}/{len(sample)}] faith={sc.faithfulness:.2f} "
                  f"correct={sc.correctness:.2f} cite={sc.citation_accuracy:.2f} "
                  f"recall@{args.k}={sc.recall_at_k:.2f}")
            if args.sleep:
                time.sleep(args.sleep)

    print("\n=== aggregate ===")
    for key in ["faithfulness", "correctness", "citation_accuracy", "recall_at_k",
                "citation_precision", "citation_recall"]:
        m = _mean([r[key] for r in rows])
        print(f"{key:20s} {m:.3f}" if m is not None else f"{key:20s} n/a")
    print(f"\nper-item -> {args.out}/eval_results.jsonl")


if __name__ == "__main__":
    main()
