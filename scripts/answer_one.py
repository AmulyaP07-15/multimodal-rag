"""Ask one question against the built corpus; get a grounded, cited answer.

Needs artifacts/ from build_corpus and a key for your provider.
  Groq (default, free):   export GROQ_API_KEY=...
  Anthropic:              export ANTHROPIC_API_KEY=...

  PYTHONPATH=. python scripts/answer_one.py --question "..."
  PYTHONPATH=. python scripts/answer_one.py --provider anthropic --question "..."
"""
import argparse

from mmrag.config import Config
from mmrag.embeddings.clip_embedder import ClipEmbedder
from mmrag.obs.trace import ConsoleExporter, Tracer
from mmrag.pipeline import build_retriever, load_artifacts


from mmrag.generate.factory import make_generator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", required=True)
    ap.add_argument("--provider", default="groq", choices=["groq", "gemini", "anthropic"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="./artifacts")
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()
    cfg = Config()

    tracer = Tracer(ConsoleExporter())
    vecs, ids, chunks = load_artifacts(args.out)
    emb = ClipEmbedder(cfg.clip_model, cfg.clip_pretrained, device=cfg.device)
    retr = build_retriever(vecs, ids, chunks, emb, tracer=tracer)
    gen = make_generator(args.provider, args.model, tracer)

    with tracer.span("answer_query", question=args.question[:60]):
        hits = retr.retrieve(args.question, args.k)
        ans = gen.answer(args.question, hits)

    print("\n--- retrieved ---")
    for h in hits:
        preview = (h.chunk.text or h.chunk.image_path or "")[:80]
        print(f"  [{h.chunk.id}] ({h.chunk.modality}, {h.score:.3f}) {preview}")
    print("\n--- answer ---")
    print(ans.text)
    print(f"\ncited: {ans.cited_chunk_ids}")


if __name__ == "__main__":
    main()
