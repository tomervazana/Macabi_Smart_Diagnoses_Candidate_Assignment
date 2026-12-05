"""Batch inference over a visits CSV.

    python -m c2d.cli --input Task/visits.csv --out predictions.jsonl
    python -m c2d.cli --unannotated-only --out reports/predictions_unannotated.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys

from c2d import config
from c2d.data import load_annotations, load_visits
from c2d.predict import Predictor


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(config.VISITS_CSV))
    ap.add_argument("--out", default="predictions.jsonl")
    ap.add_argument("--detail", action="store_true", help="include channel provenance")
    ap.add_argument(
        "--unannotated-only",
        action="store_true",
        help="only the 90 visits with no physician annotations (the qualitative demo set)",
    )
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    visits = load_visits(args.input)
    ids = sorted(visits)
    if args.unannotated_only:
        annotated = set(load_annotations())
        ids = [v for v in ids if v not in annotated]
    if args.limit:
        ids = ids[: args.limit]

    predictor = Predictor.load()
    with open(args.out, "w", encoding="utf-8") as fh:
        for i, vid in enumerate(ids, start=1):
            result = predictor.predict(visits[vid], include_detail=args.detail)
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")
            if i % 100 == 0:
                print(f"  {i}/{len(ids)}", file=sys.stderr)
    print(f"wrote {len(ids)} predictions to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
