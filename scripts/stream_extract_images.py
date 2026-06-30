"""Read the WebQA image tsv from STDIN (streamed out of the .7z by 7z -so) and
write only the images your selected questions need. The full tsv is never saved
to disk, so peak storage stays tiny.

  7z x -so imgs.7z.001 | KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=. \
      python scripts/stream_extract_images.py --n 300
"""
import argparse
import base64
import json
import os
import sys

from mmrag.config import Config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--splits", default="val")
    args = ap.parse_args()
    cfg = Config()
    os.makedirs(cfg.image_cache, exist_ok=True)

    data = json.load(open(cfg.webqa_json))
    keys = [k for k in data if data[k].get("split") in args.splits.split(",")][:args.n]
    need = set()
    for k in keys:
        for kind in ("img_posFacts", "img_negFacts"):
            for f in data[k].get(kind, []):
                need.add(str(int(f["image_id"])))
    print(f"{len(keys)} questions need {len(need)} images. streaming...", file=sys.stderr)

    got = 0
    for line in sys.stdin:
        tab = line.find("\t")
        if tab < 0:
            continue
        iid = line[:tab].strip()
        if iid in need:
            try:
                with open(os.path.join(cfg.image_cache, f"{iid}.jpg"), "wb") as w:
                    w.write(base64.b64decode(line[tab + 1:].strip()))
                got += 1
                if got % 50 == 0:
                    print(f"  extracted {got}/{len(need)}", file=sys.stderr)
            except Exception:
                pass
            if got == len(need):
                break
    print(f"done: extracted {got}/{len(need)} images -> {cfg.image_cache}", file=sys.stderr)


if __name__ == "__main__":
    main()