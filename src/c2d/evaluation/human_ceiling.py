"""The human ceiling: how well one physician predicts the other two.

Comparing a model against 1.0 would be misleading here. The three physicians agree on
the rank-1 code in 510/510 visits but disagree about how many secondary problems to
code, so perfect set agreement is not attainable even in principle. The fair target is
leave-one-annotator-out: score each physician's own codes against the reference derived
from the other two, with the identical metrics the model is scored by.
"""
from __future__ import annotations

import itertools

from c2d.data import Annotation
from c2d.evaluation.metrics import Aggregate, f1_of, jaccard


def leave_one_out(
    annotations: dict[str, Annotation], visit_ids: list[str], reference: str = "majority"
) -> dict:
    """Score each annotator against the other two under `reference`.

    With three annotators, 'majority' over the remaining two means the codes they both
    chose, and 'union' means either of them. Reported per annotator and pooled.
    """
    per_annotator: dict[str, Aggregate] = {}
    pooled = Aggregate(name=f"human_loo_{reference}")

    for vid in visit_ids:
        ann = annotations.get(vid)
        if ann is None or len(ann.by_annotator) < 3:
            continue
        for held, codes in ann.by_annotator.items():
            others = {a: c for a, c in ann.by_annotator.items() if a != held}
            sub = Annotation(visit_id=vid, by_annotator=others)
            ref = sub.reference(reference)
            if not ref:
                continue
            agg = per_annotator.setdefault(held, Aggregate(name=held))
            # the annotator's own ranked list is the 'prediction'
            agg.add(codes, set(codes), ref, primary=sub.primary)
            pooled.add(codes, set(codes), ref, primary=sub.primary)

    return {
        "reference": reference,
        "pooled": pooled.summary(),
        "per_annotator": {a: g.summary() for a, g in sorted(per_annotator.items())},
    }


def pairwise_agreement(
    annotations: dict[str, Annotation], visit_ids: list[str] | None = None
) -> dict:
    """Raw pairwise agreement between physicians, independent of any reference choice."""
    f1s, jacs, same_primary, n = [], [], 0, 0
    ids = visit_ids if visit_ids is not None else list(annotations)
    for vid in ids:
        ann = annotations.get(vid)
        if ann is None:
            continue
        sets = {a: set(c) for a, c in ann.by_annotator.items()}
        firsts = {a: c[0] for a, c in ann.by_annotator.items() if c}
        for a, b in itertools.combinations(sorted(sets), 2):
            f1s.append(f1_of(sets[a], sets[b]))
            jacs.append(jaccard(sets[a], sets[b]))
            if a in firsts and b in firsts:
                n += 1
                same_primary += firsts[a] == firsts[b]
    return {
        "n_visits": len(ids),
        "n_pairs": len(f1s),
        "pairwise_f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
        "pairwise_jaccard": round(sum(jacs) / len(jacs), 4) if jacs else None,
        "rank1_agreement": round(same_primary / n, 4) if n else None,
    }
