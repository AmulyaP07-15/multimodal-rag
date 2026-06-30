from abc import ABC, abstractmethod
import numpy as np


class Embedder(ABC):
    """Maps text and images into one shared vector space."""
    dim: int

    @abstractmethod
    def embed_text(self, texts: list[str]) -> np.ndarray: ...

    @abstractmethod
    def embed_images(self, image_paths: list[str]) -> np.ndarray: ...
