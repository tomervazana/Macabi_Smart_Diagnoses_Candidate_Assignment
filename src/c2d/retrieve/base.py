"""Shared types for the retrieval channels.

Every channel maps one problem block to scored ICD-10-CM candidates. Scores are
cosine-like and live in [0, 1] so that channels can be fused without re-weighting
(the same property xMEN relies on when it ensembles lexical and dense retrievers).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from c2d.nlp.segment import Block


@dataclass
class Candidate:
    code: str
    score: float
    channel: str
    #: what in the terminology or in the training data produced this candidate --
    #: carried through to the API so a suggestion can always be traced back
    matched_on: str = ""
    meta: dict = field(default_factory=dict)


class Channel(Protocol):
    name: str

    def candidates(self, block: Block, top_k: int) -> list[Candidate]:
        ...


def normalize_hebrew(text: str) -> str:
    """Light normalisation shared by every lexical index.

    Strips niqqud and the geresh/gershayim variants that Hebrew abbreviations use
    inconsistently, and folds final-form letters so that e.g. a word-final mem matches
    its medial form inside character n-grams.
    """
    import re
    import unicodedata

    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"[֑-ׇ]", "", text)  # niqqud / cantillation
    text = text.replace("׳", "'").replace("״", '"')
    text = text.translate(str.maketrans("ךםןףץ", "כמנפצ"))
    return re.sub(r"\s+", " ", text).strip()
