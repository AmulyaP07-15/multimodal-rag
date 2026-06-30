"""Embed the WebQA corpus ONCE and save the artifacts every index arm reuses.

Output (to --out, default ./artifacts):
  embeddings.npy   (N, dim) float32, row i belongs to ids[i]
  chunks.jsonl     one Chunk per line, same row order
  queries.jsonl    questions + gold source ids for recall scoring

Then it builds a Flat index and runs one query end to end as a sanity check.

Run (full, needs WebQA_train_val.json + imgs.tsv + imgs.lineidx under ./data):
  PYTHONPATH=. python scripts/build_corpus.py

Run (text-only, needs only WebQA_train_val.json; skips the giant image download):
  PYTHONPATH=. python scripts/build_corpus.py --text-only --n 300
"""
import argparse
import json
import os
from dataclasses import asdict

import numpy as np

from mmrag.config import Config
from mmrag.data.webqa import WebQAImages, load_webqa
from mmrag.embeddings.clip_embedder import ClipEmbedder
from mmrag.index.factory import make_index
from mmrag.retrieve import Retriever


def batched(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def main(cfg=Config(), out_dir="./artifacts", text_only=False, n=None, images_from_cache=False):
    os.makedirs(out_dir, exist_ok=True)
    n_questions = n if n is not None else cfg.n_questions

    if text_only:
        images = None
        print("text-only mode: image facts are skipped, no imgs.tsv needed")
    else:
        images = WebQAImages(cfg.webqa_tsv, cfg.webqa_lineidx, cfg.image_cache)

    chunks, queries = load_webqa(
        cfg.webqa_json, splits=cfg.splits, n_questions=n_questions,
        include_distractors=cfg.include_distractors, images=images,
        require_text_gold=text_only, cached_only=images_from_cache,
    )
    ids = list(chunks.keys())
    n_text = sum(c.modality == "text" for c in chunks.values())
    n_img = sum(c.modality == "image" for c in chunks.values())
    print(f"corpus: {len(ids)} chunks ({n_text} text / {n_img} image), "
          f"{len(queries)} queries")

    if not text_only and n_img and not images_from_cache:
        image_ids = [c.source_id for c in chunks.values() if c.modality == "image"]
        print(f"extracting {len(image_ids)} images from tsv...")
        images.extract_many(image_ids)

    emb = ClipEmbedder(cfg.clip_model, cfg.clip_pretrained, device=cfg.device,
                       normalize=cfg.normalize)
    print(f"embedder dim = {emb.dim}")

    vecs = np.zeros((len(ids), emb.dim), dtype="float32")
    text_rows = [(i, chunks[c].text) for i, c in enumerate(ids)
                 if chunks[c].modality == "text"]
    img_rows = [(i, chunks[c].image_path) for i, c in enumerate(ids)
                if chunks[c].modality == "image"]

    for batch in batched(text_rows, 256):
        rows, texts = zip(*batch)
        vecs[list(rows)] = emb.embed_text(list(texts))
    bad = 0
    for batch in batched(img_rows, 64):
        rows, paths = zip(*batch)
        try:
            vecs[list(rows)] = emb.embed_images(list(paths))
        except Exception:
            # one corrupt image should not kill the whole build: retry per image
            for r, p in zip(rows, paths):
                try:
                    vecs[r] = emb.embed_images([p])[0]
                except Exception:
                    bad += 1            # leaves a zero vector, chunk stays in corpus
    if bad:
        print(f"skipped {bad} unreadable images (zero-vector fallback)")

    np.save(os.path.join(out_dir, "embeddings.npy"), vecs)
    with open(os.path.join(out_dir, "chunks.jsonl"), "w") as f:
        for c in ids:
            f.write(json.dumps(asdict(chunks[c])) + "\n")
    with open(os.path.join(out_dir, "queries.jsonl"), "w") as f:
        for q in queries:
            d = {**q.__dict__, "gold_source_ids": sorted(q.gold_source_ids)}
            f.write(json.dumps(d) + "\n")
    print(f"saved embeddings.npy {vecs.shape}, chunks.jsonl, queries.jsonl -> {out_dir}")

    index = make_index("flat", emb.dim)
    index.build(vecs, ids)
    retr = Retriever(index, emb, chunks)
    # first query that has at least one retrievable gold source in this corpus
    q0 = next((q for q in queries
               if q.gold_source_ids & set(ids)), queries[0])
    hits = retr.retrieve(q0.question, cfg.top_k)
    got = {h.chunk.source_id for h in hits}
    gold_here = q0.gold_source_ids & set(ids)
    recall = len(got & gold_here) / max(1, len(gold_here))
    print(f"\nsanity query: {q0.question!r}")
    print(f"gold sources in corpus: {sorted(gold_here)}")
    print(f"top-{cfg.top_k} hits: {[h.chunk.source_id for h in hits]}")
    print(f"recall@{cfg.top_k}: {recall:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-only", action="store_true",
                    help="skip image facts; needs only WebQA_train_val.json")
    ap.add_argument("--images-from-cache", action="store_true",
                    help="use only images already extracted to the cache (subset path)")
    ap.add_argument("--n", type=int, default=None, help="number of questions")
    ap.add_argument("--out", default="./artifacts")
    args = ap.parse_args()
    main(out_dir=args.out, text_only=args.text_only, n=args.n,
         images_from_cache=args.images_from_cache)
