from dataclasses import dataclass
from typing import Literal, Optional

Modality = Literal["text", "image"]


@dataclass
class Chunk:
    """One retrievable unit, text or image, embedded into the shared CLIP space.

    Embeddings live in the index, not here, so this stays lightweight. source_id
    groups chunks by the document they came from, which is what citation attaches to.
    """
    id: str
    modality: Modality
    source_id: str
    text: Optional[str] = None
    image_path: Optional[str] = None


@dataclass
class Retrieved:
    chunk: Chunk
    score: float
