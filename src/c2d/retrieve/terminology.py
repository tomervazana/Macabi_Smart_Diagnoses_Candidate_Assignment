"""Terminology channel: zero-shot retrieval against the ICD-10-CM release itself.

This is the only channel that can reach a code the system has never seen coded, which
on this dataset is just over half the test blocks. It is also what keeps the system
grounded in the official FY2027 terminology rather than in 306 training visits.

Matching happens Hebrew-to-Hebrew, against descriptions translated once at build time.
Galperin et al. (Findings of ACL 2022) take the same route for Hebrew UMLS linking, and
it is what makes character n-gram matching possible at all: that half of xMEN's winning
ensemble is worthless across scripts.

Two stages, mirroring xMEN's lexical candidate generation plus reranking:
  1. BM25 over word tokens, scored by summing precomputed sparse columns.
  2. Character n-gram cosine over the shortlist, which absorbs Hebrew morphology.

Each note line is scored separately and the best one wins. Concatenating the complaint
with its finding line dilutes the query: 'בירור סיבת האנמיה טרם הושלם' retrieves D64.9
on its own but is drowned out when joined to a sentence about pallor and fatigue.
"""
from __future__ import annotations

import joblib
import numpy as np
from sklearn.preprocessing import normalize

from c2d import config
from c2d.icd.index_model import TerminologyIndex, tokenize
from c2d.nlp import laterality
from c2d.nlp.segment import Block, is_negated
from c2d.retrieve.base import Candidate, normalize_hebrew

SHORTLIST = 400
#: default weight on the character n-gram cosine versus the BM25 prior; chosen on the
#: dev split by c2d.evaluation.run_eval rather than by hand
COSINE_WEIGHT = 0.65
#: category-level codes stay reachable but a billable leaf is preferred
NONBILLABLE_PENALTY = 0.88
#: candidates drawn from a negated line are damped rather than dropped
NEGATION_PENALTY = 0.7
#: a finding line names the diagnosis as often as the complaint does, so it is scored
#: on equal terms; the complaint only breaks ties
PROBLEM_LINE_BONUS = 1.02


class TerminologyChannel:
    name = "terminology"

    def __init__(
        self,
        index: TerminologyIndex,
        shortlist: int = SHORTLIST,
        cosine_weight: float = COSINE_WEIGHT,
    ):
        self.index = index
        self.shortlist = shortlist
        self.cosine_weight = cosine_weight
        self._char_q = index.char_vectorizer

    @classmethod
    def load(cls, path=None, cosine_weight: float | None = None) -> "TerminologyChannel":
        path = path or config.TERMINOLOGY_INDEX
        if not path.exists():
            raise SystemExit(f"missing {path}; run `python scripts/build_artifacts.py` first")
        if cosine_weight is None:
            from c2d.retrieve.fuse import FusionParams

            cosine_weight = FusionParams.load().cosine_weight
        return cls(joblib.load(path), cosine_weight=cosine_weight)

    def _bm25_scores(self, text: str) -> np.ndarray | None:
        term_ids = [
            self.index.vocab[t] for t in set(tokenize(text)) if t in self.index.vocab
        ]
        if not term_ids:
            return None
        return np.asarray(self.index.bm25[:, term_ids].sum(axis=1)).ravel()

    def candidates(self, block: Block, top_k: int = 25) -> list[Candidate]:
        lines = [ln for ln in block.lines if ln.payload.strip()]
        if not lines:
            return []

        # shortlist on the whole block for recall, then score line by line for precision
        bm25 = self._bm25_scores(block.query)
        if bm25 is None or not bm25.any():
            return []
        n = min(self.shortlist, bm25.size)
        shortlist = np.argpartition(-bm25, n - 1)[:n]
        bm25_top = bm25[shortlist]
        bm25_norm = bm25_top / (bm25_top.max() or 1.0)

        cand_v = normalize(self._char_q.transform([self.index.docs[i] for i in shortlist]))
        best = np.full(len(shortlist), -1.0)
        best_line = [lines[0]] * len(shortlist)
        for line in lines:
            q_v = normalize(self._char_q.transform([normalize_hebrew(line.payload)]))
            cos = np.asarray((cand_v @ q_v.T).todense()).ravel()
            score = self.cosine_weight * cos + (1.0 - self.cosine_weight) * bm25_norm
            if line.role == "problem":
                score = score * PROBLEM_LINE_BONUS
            if is_negated(line.payload):
                score = score * NEGATION_PENALTY
            improved = score > best
            best = np.where(improved, score, best)
            for j in np.flatnonzero(improved):
                best_line[j] = line

        # laterality is encoded in the code, so a side mismatch has to be punished
        sides = np.fromiter(
            (
                laterality.agreement(
                    best_line[j].payload, self.index.descriptions[shortlist[j]]
                )
                for j in range(len(shortlist))
            ),
            dtype=np.float32,
            count=len(shortlist),
        )
        score = best * sides
        score = np.where(self.index.billable[shortlist], score, score * NONBILLABLE_PENALTY)
        score = np.clip(score, 0.0, 1.0)

        order = np.argsort(-score)[:top_k]
        return [
            Candidate(
                code=self.index.codes[shortlist[j]],
                score=float(score[j]),
                channel=self.name,
                matched_on=self.index.he_descriptions[shortlist[j]]
                or self.index.descriptions[shortlist[j]],
                meta={
                    "english": self.index.descriptions[shortlist[j]],
                    "bm25": round(float(bm25_norm[j]), 4),
                    "laterality": round(float(sides[j]), 2),
                    "matched_line": best_line[j].payload,
                },
            )
            for j in order
        ]
