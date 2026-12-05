"""Frozen train/dev/test split over the 510 annotated visits.

Split by visit, not by block, because that is the realistic deployment unit. Everything
the system fits -- the case-based memory, the fusion weights, the emission threshold,
the specialty prior, the score calibration -- sees train+dev only; test is scored once.

The 90 unannotated visits are not in any split: they cannot be scored and are used only
as a qualitative demo.

The split is written to splits.json and committed, so results are reproducible even if
this code changes.
"""
from __future__ import annotations

import hashlib
import json

from c2d import config
from c2d.data import load_annotations

FRACTIONS = {"train": 0.60, "dev": 0.20, "test": 0.20}


def _stable_unit(visit_id: str, seed: int) -> float:
    """Deterministic value in [0,1) from the visit id -- stable across Python versions.

    random.shuffle would also work, but hashing means adding a visit never reshuffles
    the ones already assigned.
    """
    h = hashlib.sha256(f"{seed}:{visit_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)


def make_splits(visit_ids: list[str], seed: int | None = None) -> dict[str, list[str]]:
    seed = config.SPLIT_SEED if seed is None else seed
    ranked = sorted(visit_ids, key=lambda v: _stable_unit(v, seed))
    n = len(ranked)
    n_train = round(n * FRACTIONS["train"])
    n_dev = round(n * FRACTIONS["dev"])
    return {
        "train": sorted(ranked[:n_train]),
        "dev": sorted(ranked[n_train : n_train + n_dev]),
        "test": sorted(ranked[n_train + n_dev :]),
    }


def load_splits() -> dict[str, list[str]]:
    """Read the committed split, building it on first use."""
    if config.SPLITS_JSON.exists():
        data = json.loads(config.SPLITS_JSON.read_text(encoding="utf-8"))
        return {k: v for k, v in data.items() if not k.startswith("_")}
    return write_splits()


def write_splits() -> dict[str, list[str]]:
    splits = make_splits(sorted(load_annotations()))
    payload = {
        "_seed": config.SPLIT_SEED,
        "_note": "Annotated visits only. Fit on train+dev; score test once.",
        **splits,
    }
    config.SPLITS_JSON.parent.mkdir(parents=True, exist_ok=True)
    config.SPLITS_JSON.write_text(
        json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return splits


def split_of(visit_id: str, splits: dict[str, list[str]] | None = None) -> str | None:
    splits = splits or load_splits()
    for name, ids in splits.items():
        if visit_id in ids:
            return name
    return None


if __name__ == "__main__":
    s = write_splits()
    print({k: len(v) for k, v in s.items()}, "->", config.SPLITS_JSON)
