"""Aggregate retrieval recall@k over the built corpus, restricted to questions
whose gold sources actually exist in this corpus (so a text-only run is scored
only on text-answerable questions). Honest denominator, no model needed beyond
the query embedder.

  KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python scripts/eval_recall.py --k 8
  KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. python scripts/eval_recall.py --k 8 --rerank --retrieve-k 50
"""
import argparse
import json

from mmrag.config import Config
from mmrag.embeddings.clip_embedder import ClipEmbedder
from mmrag.pipeline import build_retriever, load_artifacts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./artifacts")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--hybrid", action="store_true", help="fuse dense + BM25 (RRF)")
    ap.add_argument("--retrieve-k", type=int, default=50, help="wide net before rerank")
    args = ap.parse_args()
    cfg = Config()

    vecs, ids, chunks = load_artifacts(args.out)
    id_set = set(ids)
    queries = [json.loads(l) for l in open(f"{args.out}/queries.jsonl")]

    # keep only questions with at least one gold source present in this corpus
    scored = []
    for q in queries:
        gold = set(q["gold_source_ids"]) & id_set
        if gold:
            scored.append((q, gold))

    print(f"{len(scored)}/{len(queries)} questions are answerable from this corpus "
          f"(have >=1 gold source present)")
    if not scored:
        print("none answerable here; if you ran --text-only, these questions need images")
        return

    emb = ClipEmbedder(cfg.clip_model, cfg.clip_pretrained, device=cfg.device)
    retr = build_retriever(vecs, ids, chunks, emb)

    source = retr
    if args.hybrid:
        from mmrag.sparse import BM25Retriever
        from mmrag.hybrid import HybridRetriever
        source = HybridRetriever(retr, BM25Retriever(chunks), rrf_k=60)
        print("hybrid retrieval: dense (CLIP) + sparse (BM25) fused with RRF")

    reranker = None
    if args.rerank:
        from mmrag.rerank import CrossEncoderReranker
        reranker = CrossEncoderReranker(device=cfg.device)
        print(f"reranking: retrieve {args.retrieve_k} -> cross-encoder -> top {args.k}")

    hits_full = 0      # all gold sources retrieved
    hits_any = 0       # at least one gold source retrieved
    recs = []
    for q, gold in scored:
        if reranker:
            cands = source.retrieve(q["question"], args.retrieve_k)
            hits = reranker.rerank(q["question"], cands, args.k)
        else:
            hits = source.retrieve(q["question"], args.k)
        got = {h.chunk.source_id for h in hits}
        found = got & gold
        recs.append(len(found) / len(gold))
        hits_any += 1 if found else 0
        hits_full += 1 if found == gold else 0

    n = len(scored)
    tag = f"@{args.k}" + ("+h" if args.hybrid else "") + ("+rr" if reranker else "")
    print(f"mean recall{tag}:      {sum(recs)/n:.3f}")
    print(f"hit-rate{tag} (>=1):   {hits_any/n:.3f}  ({hits_any}/{n})")
    print(f"full-recall{tag}:      {hits_full/n:.3f}  ({hits_full}/{n})")


if __name__ == "__main__":
    main()
