"""Run the SAME query set across index arms and compare answer quality plus size.

Arms: flat (full precision) | pq | turboquant.
Held constant: embeddings, retriever, generator, judge. Only the index changes, so
any answer-quality delta is attributable to compression. Per arm, report:
  - index size_bytes and the shrink factor vs flat
  - recall@k vs the flat neighbour set (retrieval fidelity)
  - faithfulness / correctness / citation_accuracy (answer quality, the centerpiece)
  - search latency

The thesis: shrink the index several-fold with no meaningful drop in answer quality.
"""
# TODO (experiment step): embed corpus -> build each arm -> run queries -> judge -> table
