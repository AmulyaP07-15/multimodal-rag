# Multimodal RAG with Index Compression

A retrieval-augmented question answering system over a corpus of text and images. A question retrieves the relevant sources across both modalities, a vision-language model writes a grounded answer with citations, and an evaluation harness scores answer quality, not just whether retrieval fired. The flagship experiment compresses the vector index up to 16x and shows the answers hold.

Built end to end on real data (WebQA) and validated by an automated test suite that runs with no API key.

## Pipeline

```
question
  -> CLIP embedding + BM25            dense + sparse retrieval over text and images
  -> Reciprocal Rank Fusion           combine the two ranked lists
  -> cross-encoder rerank             reorder, keep the top k
  -> vision-language model            grounded answer with citations (sees the images)
  -> LLM-as-judge + deterministic metrics
```

Text and images live in one shared CLIP space, so a text question retrieves images and text together. The vision generator receives retrieved images as pixels, not captions. The index sits behind one interface, so full precision, Product Quantization, and TurboQuant are interchangeable and the compression experiment changes nothing else.

## Results

Measured on the WebQA validation set. These are multi-hop questions, where the answer usually needs two separate facts combined.

### Retrieval, with each stage isolated

Full-recall is the strict case where both required facts must land in the top 8.

| stage | mean recall@8 | hit-rate@8 | full-recall@8 |
|---|---|---|---|
| dense (CLIP) | 0.648 | 0.870 | 0.427 |
| + cross-encoder rerank | 0.836 | 0.953 | 0.720 |
| + hybrid BM25 fusion | 0.919 | 0.990 | 0.847 |

Full-recall doubled. Each stage contributes a clean, separable gain, and the whole ablation runs locally with no API cost.

### Retrieval gains carried through to answer quality

Scored by an independent LLM judge plus deterministic citation checks.

| metric | baseline | full stack |
|---|---|---|
| faithfulness | 0.77 | 0.95 |
| correctness | 0.48 | 0.82 |
| citation accuracy | 0.53 | 0.96 |
| citation recall | 0.32 | 0.66 |

Better retrieval produced measurably better and better-grounded answers, end to end.

### Index compression held quality

Same embeddings, same queries, only the index changes.

| index | bytes/vector | shrink | neighbour fidelity | recall@8 |
|---|---|---|---|---|
| full precision | 3072 | 1x | 1.000 | 0.648 |
| TurboQuant 4-bit | 384 | 8x | 0.948 | 0.644 |
| TurboQuant 2-bit | 192 | 16x | 0.870 | 0.651 |
| Product Quantization | 64 | 48x | 0.726 | 0.514 |

TurboQuant at 2 bits is 16x smaller than full precision and holds task recall at 0.651, even with full precision's 0.648, while needing no training data so indexing is near instant.

## Engineering highlights

**Clean experimental design.** The vector index is the only thing that changes between compression arms. Same embeddings, retriever, generator, and judge, so any quality difference is attributable to the index alone.

**Provider-agnostic by design.** Generators, judges, retrievers, and indexes sit behind small interfaces. Swapping the text model for a vision model, or one LLM provider for another, is a config change, not a rewrite. The project ships with Groq, Gemini, and Anthropic generators.

**TurboQuant implemented from the paper.** Random rotation plus a data-free per-coordinate quantizer with inner-product-preserving search, verified against full precision on held-out vectors to 0.005 inner-product error.

**Observability built in.** Every query emits an OpenTelemetry-shaped trace across retrieve, rerank, generate, and judge, with timings and token counts, exported to JSONL with no collector required.

**Measurement you can trust.** Recall is scored only against gold sources actually present in the corpus, and a citation is accepted only if it points at a source the model was given.

## Tech stack

Python. CLIP via open_clip (ViT-L-14) for the shared text-image space. FAISS for vector search. BM25 via rank_bm25 for sparse retrieval. Cross-encoder reranking via sentence-transformers. Generation via Gemini (vision), Groq (Llama 3.3 70B), or Anthropic, with Qwen3 32B as the judge. Custom tracing and evaluation harness.

## Tested

Ten suites covering the index math, the WebQA loader and image decoding, retrieval, the generators and judge, the reranker, hybrid fusion, the Gemini vision path, and TurboQuant. All pass with no API key or model download.

```
PYTHONPATH=. python tests/test_turboquant.py
PYTHONPATH=. python tests/test_gemini.py
```

## Run it

```
pip install -r requirements.txt
```

Text run, no API key needed for the retrieval ablation:

```
PYTHONPATH=. python scripts/build_corpus.py --text-only --n 300
PYTHONPATH=. python scripts/eval_recall.py --k 8 --hybrid --rerank
PYTHONPATH=. python scripts/run_experiment.py --k 8 --turbo-bits 4,2
```

Multimodal run, images plus text with a vision model:

```
# needs WebQA imgs.tsv + imgs.lineidx in ./data
PYTHONPATH=. python scripts/build_corpus.py --n 300
export GEMINI_API_KEY=...
PYTHONPATH=. python scripts/eval_answers.py --provider gemini --n 25 --hybrid --rerank
```

Ask a single question end to end:

```
PYTHONPATH=. python scripts/answer_one.py --provider gemini --question "your question"
```

## Roadmap

Scale the answer-quality evaluation to a larger sample, add a matched-budget TurboQuant versus PQ line, and bring a multimodal reranker so image relevance is scored on pixels rather than captions.

## Credit

TurboQuant is from Zandieh, Daliri, Hadian, and Mirrokni, 2025 (arXiv:2504.19874). WebQA is from Chang et al. The system here is my own implementation.
