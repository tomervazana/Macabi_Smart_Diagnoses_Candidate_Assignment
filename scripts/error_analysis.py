"""Error taxonomy over the dev split, with sampled examples.

Run after the evaluation:  python scripts/error_analysis.py [--split dev] [--examples 3]

Categories are assigned per *reference* code that the system got wrong, by comparing it
to the system's own best guess for the same problem block. The point is to separate the
error classes that matter clinically -- a laterality flip or a specificity slip is a very
different failure from naming the wrong body system.
"""
from __future__ import annotations

import argparse
import collections
import json

from c2d import config
from c2d.data import load_annotations, load_visits
from c2d.evaluation.splits import load_splits
from c2d.icd.hierarchy import category, shared_prefix_len
from c2d.predict import Predictor
from c2d.retrieve.casebased import align_blocks


def classify_error(gold: str, predicted: str | None) -> str:
    if predicted is None:
        return "no_candidate"
    if predicted == gold:
        return "correct"
    if category(predicted) != category(gold):
        return "wrong_category"
    g, p = gold.replace(".", ""), predicted.replace(".", "")
    shared = shared_prefix_len(gold, predicted)
    if g.startswith(p):
        return "too_general"       # predicted an ancestor of the gold code
    if p.startswith(g):
        return "too_specific"      # predicted a descendant of the gold code
    if shared >= len(g) - 1 and len(g) == len(p):
        return "wrong_laterality_or_digit"
    return "same_category_wrong_code"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    # test by default: the shipped model's case memory is fit on train+dev, so scoring
    # dev with it reports memorised blocks as successes
    ap.add_argument("--split", default="test", choices=("train", "dev", "test"))
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--out", default=str(config.REPORTS / "error_analysis.json"))
    args = ap.parse_args(argv)

    visits, annotations, splits = load_visits(), load_annotations(), load_splits()
    predictor = Predictor.load()
    counts: collections.Counter = collections.Counter()
    examples: dict[str, list[dict]] = collections.defaultdict(list)

    for vid in splits[args.split]:
        for block, gold, _ in align_blocks(visits[vid], annotations[vid]):
            cands = predictor.block_candidates(block)
            best = cands[0].code if cands else None
            kind = classify_error(gold, best)
            counts[kind] += 1
            if kind != "correct" and len(examples[kind]) < args.examples:
                examples[kind].append(
                    {
                        "visit_id": vid,
                        "block": block.query,
                        "gold": gold,
                        "predicted": best,
                        "predicted_term": cands[0].matched_on if cands else None,
                        "gold_in_top5": gold in [c.code for c in cands[:5]],
                    }
                )

    total = sum(counts.values())
    summary = {
        "split": args.split,
        "n_blocks": total,
        "counts": dict(counts.most_common()),
        "share": {k: round(v / total, 4) for k, v in counts.most_common()},
        "examples": examples,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False)

    print(f"{total} {args.split} blocks")
    for kind, n in counts.most_common():
        print(f"  {kind:<28} {n:>4}  {n/total:>6.1%}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
