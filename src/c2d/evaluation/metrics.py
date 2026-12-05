"""Metrics for code-set prediction against physician annotations.

There is no single gold label, so nothing here assumes one: a reference is whatever set
of codes a chosen definition (union / majority / strict) yields, and the same metrics
are applied to a physician's own codes to get the human ceiling.

Three things are measured separately because they fail for different reasons:
  * which codes are produced at all  -> set precision / recall / F1
  * whether the main diagnosis is right -> primary top-1 accuracy
  * how near a miss is              -> hierarchical partial credit
plus whether the emitted score means anything -> calibration.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from c2d.icd.hierarchy import category, hierarchical_similarity


@dataclass
class SetCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: "SetCounts") -> "SetCounts":
        return SetCounts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def counts(pred: set[str], ref: set[str]) -> SetCounts:
    return SetCounts(len(pred & ref), len(pred - ref), len(ref - pred))


def f1_of(pred: set[str], ref: set[str]) -> float:
    return counts(pred, ref).f1


def jaccard(pred: set[str], ref: set[str]) -> float:
    union = pred | ref
    return len(pred & ref) / len(union) if union else 1.0


# -- ranking ---------------------------------------------------------------------


def recall_at_k(ranked: list[str], ref: set[str], k: int) -> float:
    """Fraction of reference codes appearing in the top k predictions."""
    if not ref:
        return float("nan")
    return len(set(ranked[:k]) & ref) / len(ref)


def mrr(ranked: list[str], ref: set[str]) -> float:
    """Reciprocal rank of the first correct code."""
    for i, code in enumerate(ranked, start=1):
        if code in ref:
            return 1.0 / i
    return 0.0


# -- hierarchical partial credit -------------------------------------------------


def hierarchical_prf(pred: set[str], ref: set[str]) -> tuple[float, float, float]:
    """Precision/recall/F1 where a near-miss earns partial credit.

    A predicted code scores its best hierarchical similarity against any reference
    code, so a laterality or specificity slip costs far less than naming the wrong
    body system.
    """
    if not pred and not ref:
        return 1.0, 1.0, 1.0
    if not pred or not ref:
        return 0.0, 0.0, 0.0
    p = sum(max(hierarchical_similarity(c, r) for r in ref) for c in pred) / len(pred)
    r = sum(max(hierarchical_similarity(c, p_) for p_ in pred) for c in ref) / len(ref)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def category_f1(pred: set[str], ref: set[str]) -> float:
    """F1 after collapsing both sides to 3-character categories."""
    return f1_of({category(c) for c in pred}, {category(c) for c in ref})


# -- calibration -----------------------------------------------------------------


@dataclass
class Calibration:
    """Reliability of the emitted confidence scores."""

    pairs: list[tuple[float, bool]] = field(default_factory=list)

    def add(self, score: float, correct: bool) -> None:
        self.pairs.append((score, bool(correct)))

    @property
    def brier(self) -> float:
        if not self.pairs:
            return float("nan")
        return sum((s - c) ** 2 for s, c in self.pairs) / len(self.pairs)

    def reliability(self, bins: int = 10) -> list[dict]:
        out = []
        for b in range(bins):
            lo, hi = b / bins, (b + 1) / bins
            sel = [
                (s, c)
                for s, c in self.pairs
                if (s >= lo and s < hi) or (b == bins - 1 and s == 1.0)
            ]
            if not sel:
                continue
            out.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "n": len(sel),
                    "mean_score": round(sum(s for s, _ in sel) / len(sel), 4),
                    "accuracy": round(sum(c for _, c in sel) / len(sel), 4),
                }
            )
        return out

    @property
    def expected_calibration_error(self) -> float:
        rel = self.reliability()
        n = sum(b["n"] for b in rel) or 1
        return sum(b["n"] * abs(b["mean_score"] - b["accuracy"]) for b in rel) / n


# -- aggregation -----------------------------------------------------------------


@dataclass
class Aggregate:
    """Accumulates per-visit results into the reported numbers."""

    name: str = ""
    micro: SetCounts = field(default_factory=SetCounts)
    per_visit_f1: list[float] = field(default_factory=list)
    exact: list[bool] = field(default_factory=list)
    primary_hits: list[bool] = field(default_factory=list)
    recall_at: dict[int, list[float]] = field(default_factory=dict)
    mrrs: list[float] = field(default_factory=list)
    hier_f1: list[float] = field(default_factory=list)
    cat_f1: list[float] = field(default_factory=list)

    def add(
        self,
        ranked: list[str],
        pred: set[str],
        ref: set[str],
        primary: str | None = None,
    ) -> None:
        self.micro = self.micro + counts(pred, ref)
        self.per_visit_f1.append(f1_of(pred, ref))
        self.exact.append(pred == ref)
        self.hier_f1.append(hierarchical_prf(pred, ref)[2])
        self.cat_f1.append(category_f1(pred, ref))
        self.mrrs.append(mrr(ranked, ref))
        for k in (1, 3, 5):
            self.recall_at.setdefault(k, []).append(recall_at_k(ranked, ref, k))
        if primary is not None:
            self.primary_hits.append(bool(ranked) and ranked[0] == primary)

    @staticmethod
    def _mean(xs: list[float]) -> float:
        xs = [x for x in xs if not math.isnan(x)]
        return sum(xs) / len(xs) if xs else float("nan")

    def summary(self) -> dict:
        return {
            "n_visits": len(self.per_visit_f1),
            "micro_precision": round(self.micro.precision, 4),
            "micro_recall": round(self.micro.recall, 4),
            "micro_f1": round(self.micro.f1, 4),
            "macro_f1": round(self._mean(self.per_visit_f1), 4),
            "exact_set_match": round(self._mean([float(e) for e in self.exact]), 4),
            "primary_top1": (
                round(self._mean([float(p) for p in self.primary_hits]), 4)
                if self.primary_hits
                else None
            ),
            "recall@1": round(self._mean(self.recall_at.get(1, [])), 4),
            "recall@3": round(self._mean(self.recall_at.get(3, [])), 4),
            "recall@5": round(self._mean(self.recall_at.get(5, [])), 4),
            "mrr": round(self._mean(self.mrrs), 4),
            "hierarchical_f1": round(self._mean(self.hier_f1), 4),
            "category_f1": round(self._mean(self.cat_f1), 4),
        }
