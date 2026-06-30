from abc import ABC, abstractmethod
import numpy as np


class VectorIndex(ABC):
    """The ONLY component that differs between experiment arms.

    Same embeddings in, same (ids, scores) out. Full-precision, PQ, and TurboQuant
    are interchangeable implementations, so the compression axis is the single
    isolated variable. Any answer-quality delta across arms is attributable to the
    index and nothing else.
    """
    dim: int

    @abstractmethod
    def build(self, vectors: np.ndarray, ids: list[str]) -> None: ...

    @abstractmethod
    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (ids[q,k] as object array of str, scores[q,k] float32)."""

    @abstractmethod
    def size_bytes(self) -> int:
        """Footprint of the stored vectors. The number the compression claim rests on."""
