from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from ..corpus import Retrieved


@dataclass
class Answer:
    text: str
    cited_chunk_ids: list[str] = field(default_factory=list)  # chunks the answer grounds in


class Generator(ABC):
    @abstractmethod
    def answer(self, query: str, context: list[Retrieved]) -> Answer:
        """VLM takes the query plus retrieved text and images and returns a grounded
        answer with the ids it cited. Citation = which retrieved chunks were used.
        Implemented in the generation step."""
