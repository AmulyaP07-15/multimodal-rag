from .base import VectorIndex
from .flat import FlatIndex
from .pq import PQIndex
from .turboquant import TurboQuantIndex


def make_index(kind: str, dim: int, **kw) -> VectorIndex:
    if kind == "flat":
        return FlatIndex(dim)
    if kind == "pq":
        return PQIndex(dim, m=kw.get("m", 64), nbits=kw.get("nbits", 8))
    if kind == "turboquant":
        return TurboQuantIndex(dim, bits=kw.get("bits", 4))
    raise ValueError(f"unknown index kind: {kind}")
