"""Case-based channel: retrieve codes from previously coded problem blocks.

This is the channel that supplies the symptom-to-diagnosis step. Terminology matching
structurally cannot do it: a block reading 'burning and frequency on urination' shares
no words with 'Urinary tract infection, site not specified', yet that is the code all
three physicians assign. Historical coded visits carry exactly that inference, which is
also why a real health system would use them.

It is fit on the train (and for the shipped model, train+dev) visits only. Block-to-code
alignment uses annotation_rank: block i takes the rank-(i+1) code. That alignment was
validated by label consistency -- 450/450 problem phrases seen three or more times map
to a single code under it, against 9.4% for a within-visit shuffled control.

Known limitation, measured rather than hidden: the dataset's problem phrases form a 1:1
bank with the codes, so this channel is near-exact on a phrase it has seen and blind on
one it has not. The evaluation reports the seen- and unseen-phrase strata separately.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from c2d.data import Annotation, Visit
from c2d.nlp.segment import Block, segment
from c2d.retrieve.base import Candidate, normalize_hebrew


@dataclass
class TrainingBlock:
    visit_id: str
    text: str
    code: str
    #: fraction of the three annotators that assigned this code (1.0, 0.67 or 0.33) --
    #: a code all three agreed on is a stronger precedent than one only one recorded
    agreement: float


def align_blocks(visit: Visit, ann: Annotation) -> list[tuple[Block, str, float]]:
    """Aligned (block, code, agreement) triples for one annotated visit.

    Visits whose block count disagrees with every annotator's list length are skipped
    rather than guessed at; that is 2 of 510 visits.
    """
    blocks = segment(visit.note_text)
    lists = [codes for codes in ann.by_annotator.values() if len(codes) == len(blocks)]
    if not lists:
        return []
    ranked = collections.Counter(tuple(c) for c in lists).most_common(1)[0][0]
    n_ann = len(ann.by_annotator) or 1
    support = collections.Counter(
        c for codes in ann.by_annotator.values() for c in set(codes)
    )
    return [
        (blk, code, support[code] / n_ann) for blk, code in zip(blocks, ranked)
    ]


class CaseBasedChannel:
    name = "casebased"

    def __init__(self, min_sim: float = 0.25):
        self.min_sim = min_sim
        self.blocks: list[TrainingBlock] = []
        self._vec: TfidfVectorizer | None = None
        self._matrix = None

    # -- fitting -----------------------------------------------------------------
    def fit(
        self,
        visits: dict[str, Visit],
        annotations: dict[str, Annotation],
        visit_ids: list[str],
    ) -> "CaseBasedChannel":
        self.blocks = []
        for vid in visit_ids:
            if vid not in annotations or vid not in visits:
                continue
            for blk, code, agreement in align_blocks(visits[vid], annotations[vid]):
                self.blocks.append(
                    TrainingBlock(
                        visit_id=vid,
                        text=normalize_hebrew(blk.query),
                        code=code,
                        agreement=agreement,
                    )
                )
        # char n-grams rather than words: Hebrew is morphologically rich and clitics
        # ('במתן', 'מתן') would otherwise be unrelated tokens
        self._vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1
        )
        self._matrix = normalize(self._vec.fit_transform(b.text for b in self.blocks))
        return self

    @property
    def is_fit(self) -> bool:
        return self._matrix is not None and len(self.blocks) > 0

    @property
    def known_codes(self) -> set[str]:
        return {b.code for b in self.blocks}

    # -- retrieval ---------------------------------------------------------------
    def candidates(self, block: Block, top_k: int = 25) -> list[Candidate]:
        if not self.is_fit:
            return []
        q = normalize(self._vec.transform([normalize_hebrew(block.query)]))
        sims = (self._matrix @ q.T).toarray().ravel()
        if not sims.size:
            return []
        n = min(top_k * 4, sims.size)
        idx = np.argpartition(-sims, n - 1)[:n]
        best: dict[str, tuple[float, str]] = {}
        for i in idx:
            sim = float(sims[i])
            if sim < self.min_sim:
                continue
            tb = self.blocks[i]
            score = sim * (0.7 + 0.3 * tb.agreement)
            if score > best.get(tb.code, (0.0, ""))[0]:
                best[tb.code] = (score, tb.text)
        out = [
            Candidate(
                code=code,
                score=min(score, 1.0),
                channel=self.name,
                matched_on=text,
                meta={"neighbour_similarity": round(score, 4)},
            )
            for code, (score, text) in best.items()
        ]
        out.sort(key=lambda c: -c.score)
        return out[:top_k]
