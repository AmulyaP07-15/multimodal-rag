"""Cross-encoder reranker. CLIP retrieves a wide net cheaply but ranks the second
hop of a multi-hop question too low; a cross-encoder reads (query, passage) jointly
and reorders, pulling buried gold up into the top k.

Sits between retrieve and generate: same Retrieved objects in and out, only the
order and the cutoff change. Image chunks fall back to their caption text, since a
text cross-encoder cannot read pixels (a later multimodal reranker would).
"""
from .corpus import Retrieved
from .obs.trace import NoopTracer


class CrossEncoderReranker:
    def __init__(self, model="cross-encoder/ms-marco-MiniLM-L-6-v2",
                 device="cpu", tracer=None):
        self.model_name = model
        self.device = device
        self.tracer = tracer or NoopTracer()
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def _text(self, chunk):
        if chunk.modality == "text":
            return chunk.text or ""
        return chunk.text or "(image)"          # caption fallback

    def rerank(self, query: str, candidates: list[Retrieved], k: int) -> list[Retrieved]:
        if not candidates:
            return []
        with self.tracer.span("rerank", model=self.model_name,
                              n_candidates=len(candidates)) as attrs:
            pairs = [(query, self._text(r.chunk)) for r in candidates]
            scores = self.model.predict(pairs)
            ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
            out = [Retrieved(chunk=r.chunk, score=float(s)) for r, s in ranked[:k]]
            attrs["n_out"] = len(out)
            return out
