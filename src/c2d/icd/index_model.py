"""The terminology index type and its tokenizer.

Kept separate from `build_index` so that the pickled artifact never references
`__main__`, and so that importing the tokenizer does not drag in scikit-learn.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from c2d import config
from c2d.retrieve.base import normalize_hebrew

BM25_K1 = 1.4
BM25_B = 0.72
MAX_INCLUSION_TERMS = 4

#: Hebrew letters, Latin letters and digits; everything else is a separator
_TOKEN = re.compile(r"[֐-׿A-Za-z0-9]+")

#: Hebrew attaches the definite article and several prepositions directly to the word,
#: so 'האנמיה' and 'אנמיה' are different strings for an exact-match index. Emitting the
#: stripped form alongside the original lets word-level BM25 match across that, while
#: keeping the original so a true exact match still scores twice.
_PREFIXES = ("ה", "ו", "ב", "ל", "מ", "כ", "ש", "וה", "וב", "ול", "כש", "מה", "בה", "לה")
_MIN_STEM = 3


def _prefix_variants(token: str) -> list[str]:
    out = [token]
    for pre in _PREFIXES:
        if token.startswith(pre) and len(token) - len(pre) >= _MIN_STEM:
            out.append(token[len(pre) :])
    return out


def tokenize(text: str, expand_prefixes: bool = True) -> list[str]:
    raw = [t for t in _TOKEN.findall(normalize_hebrew(text).lower()) if len(t) > 1]
    if not expand_prefixes:
        return raw
    return [v for t in raw for v in _prefix_variants(t)]


@dataclass
class TerminologyIndex:
    """Everything the terminology channel needs at runtime."""

    codes: list[str]
    docs: list[str]              # retrieval text, normalised
    descriptions: list[str]      # English description, for display/evidence
    he_descriptions: list[str]   # Hebrew description, for display/evidence
    categories: list[str]        # 3-char category, for hierarchical credit
    chapters: list[str]
    billable: np.ndarray         # bool: leaf of the FY2027 tabular tree
    vocab: dict[str, int]
    bm25: sp.csc_matrix          # docs x terms, BM25-weighted
    char_vectorizer: TfidfVectorizer
    release: str = config.ICD_RELEASE

    def code_index(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self.codes)}
