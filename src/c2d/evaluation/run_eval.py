"""Run the full evaluation and write reports/.

Methodology, in one place:

  * The 510 annotated visits are split 60/20/20 by visit id with a pinned seed
    (`splits.json`). The 90 unannotated visits are never scored.
  * Fusion weights, the emission thresholds and the score calibrator are chosen on
    **dev**, with the case-based memory fit on **train** only.
  * The reported test numbers use the shipped configuration: case-based memory fit on
    train+dev, parameters frozen from dev. Test is scored once.
  * Every number is reported against all three reference definitions, because there is
    no single gold label.
  * Results are compared against the leave-one-annotator-out human ceiling, not 1.0.
  * Block-level results are split by whether the block's problem phrase was seen in
    training, which is what separates memorisation from generalisation.

Usage:  python -m c2d.evaluation.run_eval
"""
from __future__ import annotations

import collections
import json
import itertools

import joblib

from c2d import config
from c2d.data import load_annotations, load_visits
from c2d.evaluation.human_ceiling import leave_one_out, pairwise_agreement
from c2d.evaluation.metrics import Aggregate, Calibration
from c2d.evaluation.splits import load_splits
from c2d.icd.hierarchy import category
from c2d.predict import Predictor
from c2d.retrieve.base import normalize_hebrew
from c2d.retrieve.casebased import CaseBasedChannel, align_blocks
from c2d.retrieve.fuse import FusionParams, ScoreCalibrator
from c2d.retrieve.terminology import TerminologyChannel

REFERENCES = ("union", "majority", "strict")


# -- helpers ---------------------------------------------------------------------


def predict_all(predictor: Predictor, visits, visit_ids) -> dict[str, list[str]]:
    """Ranked codes per visit. Computed once per variant and reused by every metric."""
    return {
        vid: [p["code"] for p in predictor.predict(visits[vid])["predictions"]]
        for vid in visit_ids
    }


def score_split(ranked_by_visit: dict[str, list[str]], annotations, reference: str) -> dict:
    agg = Aggregate(name=reference)
    for vid, ranked in ranked_by_visit.items():
        ann = annotations[vid]
        ref = ann.reference(reference)
        if not ref:
            continue
        agg.add(ranked, set(ranked), ref, primary=ann.primary)
    return agg.summary()


def block_level(predictor: Predictor, visits, annotations, visit_ids, train_phrases) -> dict:
    """Per-block top-1/top-5 accuracy, split by seen vs unseen problem phrase."""
    stats: dict[str, collections.Counter] = {
        "seen": collections.Counter(),
        "unseen": collections.Counter(),
    }
    for vid in visit_ids:
        for blk, code, _ in align_blocks(visits[vid], annotations[vid]):
            stratum = "seen" if normalize_hebrew(blk.query) in train_phrases else "unseen"
            cands = predictor.block_candidates(blk)
            codes = [c.code for c in cands]
            s = stats[stratum]
            s["n"] += 1
            s["top1"] += bool(codes) and codes[0] == code
            s["top5"] += code in codes[:5]
            s["cat_top1"] += bool(codes) and category(codes[0]) == category(code)
    out = {}
    total = collections.Counter()
    for k, s in stats.items():
        total.update(s)
        n = s["n"] or 1
        out[k] = {
            "n_blocks": s["n"],
            "top1": round(s["top1"] / n, 4),
            "top5": round(s["top5"] / n, 4),
            "category_top1": round(s["cat_top1"] / n, 4),
        }
    n = total["n"] or 1
    out["all"] = {
        "n_blocks": total["n"],
        "top1": round(total["top1"] / n, 4),
        "top5": round(total["top5"] / n, 4),
        "category_top1": round(total["cat_top1"] / n, 4),
    }
    return out


def tune_cosine_weight(index, visits, annotations, dev_ids) -> tuple[float, dict]:
    """Stage 1: pick the terminology channel's cosine/BM25 balance on dev.

    Scored by terminology-only block-level top-1, which isolates this parameter from
    the fusion thresholds and is far cheaper than a full joint grid.
    """
    blocks = [
        (b, c) for vid in dev_ids for b, c, _ in align_blocks(visits[vid], annotations[vid])
    ]
    trace = {}
    best_w, best_acc = 0.65, -1.0
    for w in (0.2, 0.35, 0.5, 0.65, 0.8):
        channel = TerminologyChannel(index, cosine_weight=w)
        hits = sum(
            1
            for b, gold in blocks
            if (cands := channel.candidates(b, top_k=1)) and cands[0].code == gold
        )
        acc = hits / max(len(blocks), 1)
        trace[str(w)] = round(acc, 4)
        if acc > best_acc:
            best_w, best_acc = w, acc
    print(f"  cosine_weight={best_w} (dev terminology-only block top1={best_acc:.4f})")
    return best_w, trace


def tune(predictor: Predictor, visits, annotations, dev_ids, cosine_weight: float) -> FusionParams:
    """Stage 2: grid search the fusion weights and thresholds on dev."""
    best, best_f1 = predictor.params, -1.0
    grid = itertools.product(
        (0.5, 0.65, 0.8, 0.95),       # w_terminology
        (0.30, 0.40, 0.50),           # emit_threshold
        (0.55, 0.70, 0.85),           # secondary_threshold
    )
    for wt, emit, secondary in grid:
        predictor.params = FusionParams(
            w_terminology=wt,
            w_casebased=1.0,
            emit_threshold=emit,
            secondary_threshold=secondary,
            cosine_weight=cosine_weight,
        )
        ranked = predict_all(predictor, visits, dev_ids)
        f1 = score_split(ranked, annotations, "majority")["macro_f1"]
        if f1 > best_f1:
            best, best_f1 = predictor.params, f1
    predictor.params = best
    print(f"  tuned on dev: {best} -> macro_f1(majority)={best_f1:.4f}")
    return best


def fit_calibrator(predictor: Predictor, visits, annotations, dev_ids) -> ScoreCalibrator:
    """Fit the calibrator on the scores it will actually be applied to.

    Fitting on the top-5 candidates per block (mostly wrong by construction) and then
    applying to the emitted predictions (mostly right) is a distribution mismatch, and
    it showed up as systematic under-confidence in the high-score bins. So the fit uses
    emitted predictions from dev, produced with calibration switched off.
    """
    previous, predictor.calibrator = predictor.calibrator, ScoreCalibrator()
    scores: list[float] = []
    correct: list[bool] = []
    try:
        for vid in dev_ids:
            ref = annotations[vid].reference("majority")
            for p in predictor.predict(visits[vid])["predictions"]:
                scores.append(p["score"])  # uncalibrated: the calibrator is identity here
                correct.append(p["code"] in ref)
    finally:
        predictor.calibrator = previous
    cal = ScoreCalibrator().fit(scores, correct)
    print(
        f"  calibrator fit on {len(scores)} emitted dev predictions "
        f"({sum(correct)} correct, is_fit={cal.is_fit})"
    )
    return cal


def calibration_report(results: dict[str, list[dict]], annotations) -> dict:
    cal = Calibration()
    for vid, preds in results.items():
        ref = annotations[vid].reference("majority")
        for p in preds:
            cal.add(p["score"], p["code"] in ref)
    return {
        "n_predictions": len(cal.pairs),
        "brier": round(cal.brier, 4),
        "expected_calibration_error": round(cal.expected_calibration_error, 4),
        "reliability": cal.reliability(),
    }


def breakdowns(ranked_by_visit, visits, annotations) -> dict:
    by_n: dict[int, Aggregate] = {}
    by_spec: dict[str, Aggregate] = {}
    by_chapter: dict[str, Aggregate] = {}
    for vid, ranked in ranked_by_visit.items():
        ann = annotations[vid]
        ref = ann.reference("majority")
        if not ref:
            continue
        by_n.setdefault(len(ref), Aggregate()).add(ranked, set(ranked), ref, ann.primary)
        by_spec.setdefault(visits[vid].physician_specialty, Aggregate()).add(
            ranked, set(ranked), ref, ann.primary
        )
        if ann.primary:
            by_chapter.setdefault(ann.primary[:1], Aggregate()).add(
                ranked, set(ranked), ref, ann.primary
            )

    def pack(d):
        return {
            str(k): {
                "n": v.summary()["n_visits"],
                "micro_f1": v.summary()["micro_f1"],
                "primary_top1": v.summary()["primary_top1"],
            }
            for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))
        }

    return {
        "by_reference_size": pack(by_n),
        "by_specialty": pack(by_spec),
        "by_icd_chapter_letter": pack(by_chapter),
    }


# -- main ------------------------------------------------------------------------


def main() -> None:
    import joblib as _joblib

    visits, annotations, splits = load_visits(), load_annotations(), load_splits()
    index = _joblib.load(config.TERMINOLOGY_INDEX)
    report: dict = {
        "icd_release": config.ICD_RELEASE,
        "icd_effective": config.ICD_EFFECTIVE,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "split_seed": config.SPLIT_SEED,
    }

    # --- annotator agreement and the human ceiling ---
    print("human ceiling ...")
    report["annotator_agreement_all"] = pairwise_agreement(annotations)
    report["human_ceiling_test"] = {
        ref: leave_one_out(annotations, splits["test"], ref)["pooled"] for ref in REFERENCES
    }
    report["human_ceiling_note"] = (
        "Leave-one-annotator-out: with three annotators, holding one out leaves two, so "
        "the 'majority' (>=2 of 2) and 'strict' (all of 2) references coincide."
    )

    # --- tune on dev with the case memory fit on train only ---
    print("tuning on dev (case memory = train only) ...")
    cosine_weight, cosine_trace = tune_cosine_weight(
        index, visits, annotations, splits["dev"]
    )
    report["dev_cosine_weight_sweep"] = cosine_trace
    terminology = TerminologyChannel(index, cosine_weight=cosine_weight)
    cb_train = CaseBasedChannel().fit(visits, annotations, splits["train"])
    predictor = Predictor(terminology, cb_train, FusionParams(cosine_weight=cosine_weight))
    params = tune(predictor, visits, annotations, splits["dev"], cosine_weight)
    calibrator = fit_calibrator(predictor, visits, annotations, splits["dev"])
    params.save()
    joblib.dump(calibrator, config.ARTIFACTS / "calibrator.joblib")

    # --- shipped model: case memory fit on train+dev, params frozen from dev ---
    print("scoring test (case memory = train+dev, params frozen) ...")
    cb_full = CaseBasedChannel().fit(visits, annotations, splits["train"] + splits["dev"])
    joblib.dump(cb_full, config.CASEBASED_INDEX)
    train_phrases = {b.text for b in cb_full.blocks}

    variants = {
        "fused": Predictor(terminology, cb_full, params, calibrator),
        "terminology_only": Predictor(terminology, None, params, calibrator),
        "casebased_only": Predictor(None, cb_full, params, calibrator),
        "fused_uncalibrated": Predictor(terminology, cb_full, params, ScoreCalibrator()),
    }

    report["test"] = {}
    ranked_cache: dict[str, dict[str, list[str]]] = {}
    for name, pred in variants.items():
        print(f"  variant: {name}")
        ranked_cache[name] = predict_all(pred, visits, splits["test"])
        report["test"][name] = {
            "visit_level": {
                ref: score_split(ranked_cache[name], annotations, ref)
                for ref in REFERENCES
            },
            "block_level": block_level(
                pred, visits, annotations, splits["test"], train_phrases
            ),
        }

    main_pred = variants["fused"]
    full_results = {
        vid: main_pred.predict(visits[vid])["predictions"] for vid in splits["test"]
    }
    report["test"]["fused"]["calibration"] = calibration_report(full_results, annotations)
    report["test"]["fused"]["breakdowns"] = breakdowns(
        ranked_cache["fused"], visits, annotations
    )
    dev_ranked = predict_all(predictor, visits, splits["dev"])
    report["dev"] = {
        "fused": {ref: score_split(dev_ranked, annotations, ref) for ref in REFERENCES}
    }

    # --- coverage of the annotated codes by the FY2027 release ---
    code_set = set(index.codes)
    annotated = {c for a in annotations.values() for c in a.union}
    report["terminology_coverage"] = {
        "codes_in_index": len(code_set),
        "billable_in_index": int(index.billable.sum()),
        "annotated_codes": len(annotated),
        "annotated_codes_missing_from_release": sorted(annotated - code_set),
    }

    config.REPORTS.mkdir(parents=True, exist_ok=True)
    out = config.REPORTS / "evaluation.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    from c2d.evaluation import report_md

    report_md.main()
    print(f"\nwrote {out}")
    print(json.dumps(report["test"]["fused"]["visit_level"]["majority"], indent=1))
    print(json.dumps(report["test"]["fused"]["block_level"], indent=1))


if __name__ == "__main__":
    main()
