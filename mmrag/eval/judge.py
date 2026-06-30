from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class Scores:
    faithfulness: float                  # answer supported by retrieved context (LLM)
    correctness: float                   # matches the gold answer in meaning (LLM)
    citation_accuracy: float             # cited items actually support the claims (LLM)
    recall_at_k: Optional[float] = None        # gold sources retrieved (deterministic)
    citation_precision: Optional[float] = None # of cited ids, fraction that are gold
    citation_recall: Optional[float] = None    # of gold ids, fraction that were cited


class Judge(ABC):
    @abstractmethod
    def score(self, query, answer, context, gold=None) -> Scores:
        """LLM-as-judge over a structured rubric. Implemented in the eval step."""
