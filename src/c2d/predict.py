"""The predictor: visit note in, scored ICD-10-CM codes with evidence out."""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib

from c2d import config
from c2d.data import Visit, load_annotations, load_visits
from c2d.icd.index_model import tokenize
from c2d.nlp.plausibility import implausible
from c2d.nlp.segment import Block, segment
from c2d.retrieve.base import Candidate
from c2d.retrieve.casebased import CaseBasedChannel
from c2d.retrieve.fuse import FusionParams, ScoreCalibrator, fuse_block
from c2d.retrieve.terminology import TerminologyChannel


@dataclass
class Prediction:
    code: str
    score: float
    evidence: str
    #: provenance, kept out of the minimal contract but useful for review
    channel: str = ""
    matched_term: str = ""
    block_index: int = 0
    #: True if this was its block's top candidate, i.e. that problem's own diagnosis
    is_block_winner: bool = False
    detail: dict = field(default_factory=dict)

    def to_minimal(self) -> dict:
        return {"code": self.code, "score": round(self.score, 4), "evidence": self.evidence}

    def to_dict(self) -> dict:
        return {
            **self.to_minimal(),
            "channel": self.channel,
            "matched_term": self.matched_term,
            "block_index": self.block_index,
            "detail": self.detail,
        }


def _best_evidence(block: Block, cand: Candidate) -> str:
    """Pick the note line that supports a code.

    The terminology channel already scores line by line, so when it backed this
    candidate its own matched line is the honest answer. The case-based channel matches
    a whole past block, which cannot discriminate between lines -- token overlap against
    it picked the referral line over the breast-lump complaint on V0001 -- so there the
    complaint line is used, falling back to the first finding when a note has none.
    """
    matched_line = (cand.meta or {}).get("terminology_matched_line")
    if matched_line:
        for ln in block.lines:
            if ln.payload == matched_line:
                return ln.payload
    if block.problem is not None and block.problem.payload:
        return block.problem.payload
    return block.evidence


class Predictor:
    def __init__(
        self,
        terminology: TerminologyChannel | None,
        casebased: CaseBasedChannel | None,
        params: FusionParams | None = None,
        calibrator: ScoreCalibrator | None = None,
        dense=None,
    ):
        self.terminology = terminology
        self.casebased = casebased
        self.dense = dense
        self.params = params or FusionParams()
        self.calibrator = calibrator or ScoreCalibrator()
        self._code_index: dict[str, int] | None = None

    # -- construction ------------------------------------------------------------
    @classmethod
    def load(cls, fit_on: tuple[str, ...] = ("train", "dev")) -> "Predictor":
        """Load the shipped model: prebuilt terminology index + case memory."""
        from c2d.evaluation.splits import load_splits

        terminology = TerminologyChannel.load()
        bundle_path = config.CASEBASED_INDEX
        if bundle_path.exists():
            casebased = joblib.load(bundle_path)
        else:
            splits = load_splits()
            ids = [v for name in fit_on for v in splits.get(name, [])]
            casebased = CaseBasedChannel().fit(load_visits(), load_annotations(), ids)
        calibrator = ScoreCalibrator()
        cal_path = config.ARTIFACTS / "calibrator.joblib"
        if cal_path.exists():
            calibrator = joblib.load(cal_path)
        # optional and off by default; returns None unless enabled and precomputed
        from c2d.retrieve.dense import DenseChannel

        dense = DenseChannel.load(terminology.index if terminology else None)
        return cls(terminology, casebased, FusionParams.load(), calibrator, dense)

    # -- inference ---------------------------------------------------------------
    def block_candidates(self, block: Block, top_k: int = None) -> list[Candidate]:
        top_k = top_k or config.CAND_PER_BLOCK
        per_channel: dict[str, list[Candidate]] = {}
        if self.terminology is not None:
            per_channel["terminology"] = self.terminology.candidates(block, top_k)
        if self.casebased is not None and self.casebased.is_fit:
            per_channel["casebased"] = self.casebased.candidates(block, top_k)
        if self.dense is not None:
            per_channel["dense"] = self.dense.candidates(block, top_k)
        return fuse_block(per_channel, self.params)

    def _english(self, code: str) -> str:
        """English description for a code, used by the plausibility rules."""
        if self.terminology is None:
            return ""
        idx = self._code_index
        if idx is None:
            idx = self._code_index = self.terminology.index.code_index()
        i = idx.get(code)
        return self.terminology.index.descriptions[i] if i is not None else ""

    def predict(self, visit: Visit, include_detail: bool = False) -> dict:
        blocks = segment(visit.note_text)
        pool: dict[str, Prediction] = {}
        dropped: list[str] = []

        fallback: Prediction | None = None
        for bi, block in enumerate(blocks):
            ranked = self.block_candidates(block)
            # drop codes the patient's sex or age rules out before anything is ranked,
            # so an impossible code is never the block winner either
            ranked = [
                c
                for c in ranked
                if not implausible(c.code, self._english(c.code), visit.sex, visit.age)
                or dropped.append(c.code)
            ]
            for rank, cand in enumerate(ranked):
                is_block_winner = rank == 0
                # a block's own best candidate is held to emit_threshold; anything
                # beyond it is a second code for the same problem and has to clear the
                # higher secondary_threshold
                threshold = (
                    self.params.emit_threshold
                    if is_block_winner
                    else self.params.secondary_threshold
                )
                prediction = Prediction(
                    code=cand.code,
                    score=self.calibrator(cand.score),
                    evidence=_best_evidence(block, cand),
                    channel=cand.channel,
                    matched_term=cand.matched_on,
                    block_index=bi,
                    is_block_winner=is_block_winner,
                    detail=cand.meta if include_detail else {},
                )
                if is_block_winner and (fallback is None or prediction.score > fallback.score):
                    fallback = prediction
                if cand.score < threshold:
                    continue
                prior = pool.get(cand.code)
                if prior is not None and prior.score >= prediction.score:
                    continue
                pool[cand.code] = prediction

        # A note with clinical content should never come back empty: if every candidate
        # was below threshold, return the single best one and let the low score say so.
        if not pool and fallback is not None:
            pool[fallback.code] = fallback

        # The physicians ranked codes in the order the note documents the problems
        # (verified: block i aligns with rank i+1), and they agree on rank 1 in 510/510
        # visits. So each block's own diagnosis is emitted in block order, and any extra
        # codes follow by score.
        out = sorted(
            pool.values(),
            key=lambda p: (not p.is_block_winner, p.block_index, -p.score),
        )[: config.MAX_PREDICTIONS]
        return {
            "visit_id": visit.visit_id,
            "n_problem_blocks": len(blocks),
            **({"filtered_implausible": sorted(set(dropped))} if include_detail and dropped else {}),
            "predictions": [
                (p.to_dict() if include_detail else p.to_minimal()) for p in out
            ],
        }
