"""Channel fusion and score calibration.

The two channels answer different questions, so they are combined with a noisy-OR
rather than a weighted average: either channel alone can justify a code, and a code
both of them like should rank above a code only one of them likes. Noisy-OR does that
while staying inside [0, 1].

The raw fused score is then mapped to something that behaves like a confidence, using
isotonic regression fit on the dev split only. Without this step the number in the
`score` field is just an uncalibrated similarity, and the API contract promises a
confidence, so it is checked (Brier / ECE) rather than asserted.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np

from c2d import config
from c2d.retrieve.base import Candidate


@dataclass
class FusionParams:
    w_terminology: float = 0.75
    w_casebased: float = 1.0
    #: only used when the optional dense channel is enabled
    w_dense: float = 0.6
    #: terminology channel: character n-gram cosine vs BM25 balance
    cosine_weight: float = 0.65
    #: a code below this fused score is only emitted if it is its block's best
    emit_threshold: float = 0.42
    #: secondary codes (not any block's winner) need to clear this instead
    secondary_threshold: float = 0.60

    def save(self, path=None) -> None:
        path = path or config.FUSION_PARAMS
        path.write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path=None) -> "FusionParams":
        path = path or config.FUSION_PARAMS
        if path.exists():
            return cls(**json.loads(path.read_text(encoding="utf-8")))
        return cls()


def fuse_block(
    per_channel: dict[str, list[Candidate]], params: FusionParams
) -> list[Candidate]:
    """Combine one block's per-channel candidates into a single ranked list."""
    weights = {
        "terminology": params.w_terminology,
        "casebased": params.w_casebased,
        "dense": params.w_dense,
    }
    merged: dict[str, dict] = {}
    for channel, cands in per_channel.items():
        w = weights.get(channel, 1.0)
        for c in cands:
            entry = merged.setdefault(
                c.code, {"prob": 1.0, "channels": {}, "matched_on": c.matched_on, "meta": {}}
            )
            contribution = max(0.0, min(1.0, w * c.score))
            entry["prob"] *= 1.0 - contribution
            entry["channels"][channel] = round(c.score, 4)
            entry["meta"].update({f"{channel}_{k}": v for k, v in c.meta.items()})
            if channel == "terminology" and "matched_line" in c.meta:
                # evidence selection needs this un-namespaced; see predict._best_evidence
                entry["meta"]["terminology_matched_line"] = c.meta["matched_line"]
            # describe the code by whichever channel backs it most strongly
            if contribution >= max(
                max(0.0, min(1.0, weights.get(ch, 1.0) * s))
                for ch, s in entry["channels"].items()
            ):
                entry["matched_on"] = c.matched_on

    out = [
        Candidate(
            code=code,
            score=1.0 - e["prob"],
            channel="+".join(sorted(e["channels"])),
            matched_on=e["matched_on"],
            meta={**e["meta"], "channel_scores": e["channels"]},
        )
        for code, e in merged.items()
    ]
    out.sort(key=lambda c: -c.score)
    return out


class ScoreCalibrator:
    """Maps a fused score to an observed probability of being in the reference set.

    Platt (logistic) scaling rather than isotonic regression. Isotonic fit on ~750 dev
    candidates produced a step function with only a few distinct outputs, so every
    prediction in a visit came back with an identical "confidence" -- well calibrated in
    aggregate but useless for telling two suggestions apart. Logistic scaling is smooth
    and strictly monotone, so it keeps the ranking and still spreads the scores out.
    """

    #: weak regularisation: the raw scores are near-bimodal (a memorised case match
    #: sits near 0.95, a terminology match near 0.65), so the logistic needs to be
    #: steep. C was chosen by 5-fold CV on the dev split -- C=100 gave dev Brier 0.081
    #: and ECE 0.024, against 0.101/0.125 uncalibrated and 0.084/0.031 for isotonic,
    #: while keeping 65 distinct outputs where isotonic collapsed to 4.
    DEFAULT_C = 100.0

    def __init__(self, method: str = "platt", C: float | None = None) -> None:
        self.method = method
        self.C = self.DEFAULT_C if C is None else C
        self._model = None

    def fit(self, scores: list[float], correct: list[bool]) -> "ScoreCalibrator":
        if len(scores) < 20 or len(set(correct)) < 2:
            return self
        x = np.asarray(scores, dtype=float).reshape(-1, 1)
        y = np.asarray(correct, dtype=int)
        if self.method == "isotonic":
            from sklearn.isotonic import IsotonicRegression

            self._model = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
            self._model.fit(x.ravel(), y.astype(float))
        else:
            from sklearn.linear_model import LogisticRegression

            self._model = LogisticRegression(C=self.C, solver="lbfgs")
            self._model.fit(x, y)
        return self

    @property
    def is_fit(self) -> bool:
        return self._model is not None

    def __call__(self, score: float) -> float:
        if self._model is None:
            return float(score)
        if self.method == "isotonic":
            return float(self._model.predict([score])[0])
        return float(self._model.predict_proba([[score]])[0, 1])


#: kept as an alias so older pickled artifacts still load
IsotonicCalibrator = ScoreCalibrator  # noqa: F401
