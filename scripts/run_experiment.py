"""The compression experiment: same embeddings, different index, measure what
compression costs. Builds Flat (full precision), PQ, and TurboQuant at one or more
bit-widths from the SAME embed-once vectors, then reports per arm:

  size/vec and shrink factor vs flat
  fidelity@k   : overlap of the arm's top-k with flat's top-k (pure compression cost)
  recall@k     : gold sources retrieved (task quality)
  search ms    : avg query latency

With --with-answers it also runs generate + judge per arm (Groq) for the headline
question: does answer quality hold as the index shrinks? That part costs API calls,
so it is off by default.

  PYTHONPATH=. python scripts/run_experiment.py --k 8 --turbo-bits 4,2
  PYTHONPATH=. python scripts/run_experiment.py --k 8 --with-answers --n 20
"""
import argparse
import json
import time

import numpy as np

from mmrag.config import Config
from mmrag.corpus import Retrieved
from mmrag.embeddings.clip_embedder import ClipEmbedder
from mmrag.index.flat import FlatIndex
from mmrag.index.pq import PQIndex
from mmrag.index.turboquant import TurboQuantIndex


def embed_all(emb, texts, batch=256):
    out = []
    for i in range(0, len(texts), batch):
        out.append(emb.embed_text(texts[i:i + batch]))
    return np.concatenate(out, 0)


def topk_ids(index, Q, k):
    t0 = time.perf_counter()
    ids, _ = index.search(Q, k)
    ms = (time.perf_counter() - t0) * 1000 / len(Q)
    return ids, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./artifacts")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=None, help="queries to score (default all answerable)")
    ap.add_argument("--pq", default="64,8", help="PQ m,nbits")
    ap.add_argument("--turbo-bits", default="4,2", help="comma-separated bit-widths")
    ap.add_argument("--with-answers", action="store_true")
    ap.add_argument("--provider", default="groq", choices=["groq", "gemini", "anthropic"])
    ap.add_argument("--gen-model", default=None)
    ap.add_argument("--judge-model", default="qwen/qwen3-32b")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = Config()

    vecs = np.load(f"{args.out}/embeddings.npy").astype("float32")
    chunks, ids = {}, []
    from mmrag.corpus import Chunk
    for line in open(f"{args.out}/chunks.jsonl"):
        c = Chunk(**json.loads(line)); chunks[c.id] = c; ids.append(c.id)
    id_set = set(ids)
    queries = [json.loads(l) for l in open(f"{args.out}/queries.jsonl")]
    answerable = [q for q in queries if set(q["gold_source_ids"]) & id_set]
    import random
    random.Random(args.seed).shuffle(answerable)
    if args.n:
        answerable = answerable[:args.n]
    print(f"corpus {len(ids)} vecs (dim {vecs.shape[1]}), scoring {len(answerable)} queries\n")

    emb = ClipEmbedder(cfg.clip_model, cfg.clip_pretrained, device=cfg.device)
    Q = embed_all(emb, [q["question"] for q in answerable])
    gold = [set(q["gold_source_ids"]) & id_set for q in answerable]

    d = vecs.shape[1]
    pq_m, pq_nbits = (int(x) for x in args.pq.split(","))
    arms = [("flat", FlatIndex(d)), ("pq", PQIndex(d, m=pq_m, nbits=pq_nbits))]
    for b in [int(x) for x in args.turbo_bits.split(",")]:
        arms.append((f"turbo{b}", TurboQuantIndex(d, bits=b)))

    results, flat_ids = {}, None
    print(f"{'arm':8} {'B/vec':>7} {'shrink':>7} {'fidelity@k':>11} "
          f"{'recall@k':>9} {'ms/q':>6}")
    for name, idx in arms:
        idx.build(vecs, ids)
        hit_ids, ms = topk_ids(idx, Q, args.k)
        if name == "flat":
            flat_ids = hit_ids
        fidelity = np.mean([len(set(hit_ids[i]) & set(flat_ids[i])) / args.k
                            for i in range(len(answerable))])
        recall = np.mean([len({*hit_ids[i]} & gold[i]) / len(gold[i])
                          for i in range(len(answerable))])
        bpv = idx.size_bytes() // len(ids)
        shrink = arms[0][1].size_bytes() / idx.size_bytes()
        results[name] = {"ids": hit_ids, "bpv": bpv, "shrink": shrink,
                         "fidelity": fidelity, "recall": recall, "ms": ms}
        print(f"{name:8} {bpv:>7} {shrink:>6.1f}x {fidelity:>11.3f} "
              f"{recall:>9.3f} {ms:>6.2f}")

    if not args.with_answers:
        print("\n(retrieval-only; add --with-answers for faithfulness/correctness/citation)")
        return

    from mmrag.generate.factory import make_generator
    from mmrag.eval.groq_judge import GroqJudge
    gen = make_generator(args.provider, args.gen_model)
    judge = GroqJudge(model=args.judge_model)
    print("\n=== answer quality per arm (generate + judge) ===")
    print(f"{'arm':8} {'faith':>6} {'correct':>8} {'cite':>6}")
    for name in results:
        f_, c_, ci_ = [], [], []
        hit_ids = results[name]["ids"]
        for i, q in enumerate(answerable):
            ctx = [Retrieved(chunks[cid], 0.0) for cid in hit_ids[i] if cid in chunks]
            ans = gen.answer(q["question"], ctx)
            sc = judge.score(q["question"], ans, ctx, "; ".join(q.get("answers", [])))
            f_.append(sc.faithfulness); c_.append(sc.correctness); ci_.append(sc.citation_accuracy)
        print(f"{name:8} {np.mean(f_):>6.3f} {np.mean(c_):>8.3f} {np.mean(ci_):>6.3f}")
    print("\nthesis check: do faith/correct hold as B/vec drops several-fold?")


if __name__ == "__main__":
    main()
