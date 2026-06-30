"""Pull ONLY the images your selected WebQA questions reference, straight out of
imgs.tsv, instead of the whole tens-of-GB corpus. Writes them as loose jpgs into
the image cache so the normal build can use them.

You still need imgs.tsv + imgs.lineidx present, BUT this lets you point at a
partial imgs.tsv: it skips any image id whose byte offset is past the end of the
file you have, so a few stitched chunks are enough.

  PYTHONPATH=. python scripts/extract_subset_images.py --n 300
then build with the same --n and NO --text-only.
"""
import argparse
import json
import os

from mmrag.config import Config
from mmrag.data.webqa import WebQAImages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--splits", default="val")
    args = ap.parse_args()
    cfg = Config()

    data = json.load(open(cfg.webqa_json))
    keys = [k for k in data if data[k].get("split") in args.splits.split(",")][:args.n]

    # every image id these questions touch (positive + negative facts)
    image_ids = set()
    for k in keys:
        for kind in ("img_posFacts", "img_negFacts"):
            for f in data[k].get(kind, []):
                image_ids.add(int(f["image_id"]))
    print(f"{len(keys)} questions reference {len(image_ids)} distinct images")

    tsv_size = os.path.getsize(cfg.webqa_tsv)
    images = WebQAImages(cfg.webqa_tsv, cfg.webqa_lineidx, cfg.image_cache)

    ok, past_end, failed = 0, 0, 0
    for iid in image_ids:
        offset = images.lineidx[iid % 10000000]
        if offset >= tsv_size:          # this image lives in a chunk you didn't stitch
            past_end += 1
            continue
        try:
            images.extract(iid)
            ok += 1
        except Exception:
            failed += 1

    print(f"extracted {ok} images -> {cfg.image_cache}")
    if past_end:
        print(f"{past_end} images are beyond your partial imgs.tsv (need more chunks)")
    if failed:
        print(f"{failed} failed to decode")
    print("now run: PYTHONPATH=. python scripts/build_corpus.py --n", args.n)


if __name__ == "__main__":
    main()
