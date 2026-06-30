"""Verify WebQA parsing and the image byte-offset seek against a fabricated mini
dataset in the real on-disk format. No model download: this checks plumbing only.
"""
import base64
import io
import json
import os
import tempfile

from PIL import Image

from mmrag.data.webqa import WebQAImages, load_webqa


def _make_image_b64(color):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


def build_fixture(d):
    # Two images with ids whose (id % 10000000) are 0 and 1 -> lineidx rows 0,1.
    img_ids = [30000000, 30000001]
    b64 = [_make_image_b64((255, 0, 0)), _make_image_b64((0, 0, 255))]

    tsv_path = os.path.join(d, "imgs.tsv")
    lineidx_path = os.path.join(d, "imgs.lineidx")
    offsets, pos = [], 0
    with open(tsv_path, "w") as f:
        for iid, b in zip(img_ids, b64):
            offsets.append(pos)
            line = f"{iid}\t{b}\n"
            f.write(line)
            pos += len(line.encode())   # byte offset, not char count
    with open(lineidx_path, "w") as f:
        f.write("\n".join(str(o) for o in offsets))

    dataset = {
        "q1": {
            "Guid": "q1", "split": "val", "Qcate": "text",
            "Q": "What color is the sky fact about?", "A": ["blue"],
            "txt_posFacts": [{"snippet_id": "s100", "fact": "The sky is blue.", "url": "u"}],
            "txt_negFacts": [{"snippet_id": "s101", "fact": "Grass is green.", "url": "u"}],
            "img_posFacts": [], "img_negFacts": [],
        },
        "q2": {
            "Guid": "q2", "split": "val", "Qcate": "color",
            "Q": "What color is the first object?", "A": ["red"],
            "txt_posFacts": [], "txt_negFacts": [],
            "img_posFacts": [{"image_id": 30000000, "caption": "a red square", "url": "u"}],
            "img_negFacts": [{"image_id": 30000001, "caption": "a blue square", "url": "u"}],
        },
    }
    json_path = os.path.join(d, "WebQA.json")
    json.dump(dataset, open(json_path, "w"))
    return json_path, tsv_path, lineidx_path


def main():
    with tempfile.TemporaryDirectory() as d:
        json_path, tsv_path, lineidx_path = build_fixture(d)
        images = WebQAImages(tsv_path, lineidx_path, os.path.join(d, "cache"))
        chunks, queries = load_webqa(json_path, splits=("val",),
                                     include_distractors=True, images=images)

        # 2 text facts (1 pos + 1 neg) + 2 image facts (1 pos + 1 neg) = 4 chunks
        assert len(chunks) == 4, f"expected 4 chunks, got {len(chunks)}"
        assert len(queries) == 2
        txt = [c for c in chunks.values() if c.modality == "text"]
        img = [c for c in chunks.values() if c.modality == "image"]
        assert len(txt) == 2 and len(img) == 2

        # gold source ids land on the positives only
        gold = {q.id: q.gold_source_ids for q in queries}
        assert gold["q1"] == {"s100"}, gold["q1"]
        assert gold["q2"] == {"30000000"}, gold["q2"]

        # image caption rode along as metadata, not as the embed target
        pos_img = chunks["30000000"]
        assert pos_img.text == "a red square" and pos_img.image_path is not None

        # the byte-offset seek decodes a real, openable image of the right size
        p0 = images.extract(30000000)
        p1 = images.extract(30000001)
        im0, im1 = Image.open(p0), Image.open(p1)
        assert im0.size == (8, 8) and im1.size == (8, 8)
        # row 0 was red, row 1 was blue -> proves we seeked to the right offsets
        assert im0.convert("RGB").getpixel((0, 0))[0] > 200, "img0 should be red"
        assert im1.convert("RGB").getpixel((0, 0))[2] > 200, "img1 should be blue"

        print(f"chunks: {len(chunks)} (text {len(txt)} / image {len(img)})")
        print(f"queries: {len(queries)}, gold q1={gold['q1']} q2={gold['q2']}")
        print(f"image seek decoded {im0.size} red + {im1.size} blue  [offsets correct]")
        print("loader + image-store plumbing OK")


if __name__ == "__main__":
    main()
