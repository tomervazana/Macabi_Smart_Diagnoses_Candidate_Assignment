"""Build every runtime artifact. Run during the Docker image build.

    python scripts/build_artifacts.py

Steps:
  1. make sure the ICD-10-CM FY2027 tabular XML is on disk (downloads it if not)
  2. build the Hebrew-side terminology retrieval index
  3. fit the case-based memory on the committed train+dev split

The Hebrew terminology itself (artifacts/icd_terms_he.json.gz) is committed, because
producing it needs a translation model and ~20 minutes; regenerate it with
`python -m c2d.icd.translate_terms`. The tuned fusion parameters and the score
calibrator are committed too, since they are chosen on the dev split by
`python -m c2d.evaluation.run_eval`.
"""
from __future__ import annotations

import joblib

from c2d import config
from c2d.data import load_annotations, load_visits
from c2d.evaluation.splits import load_splits
from c2d.icd import build_index, fetch
from c2d.retrieve.casebased import CaseBasedChannel


def main() -> None:
    print("[1/3] ICD-10-CM release")
    fetch.ensure()

    print("\n[2/3] terminology index")
    if config.TERMINOLOGY_INDEX.exists():
        print(f"  {config.TERMINOLOGY_INDEX.name} already present, skipping")
    else:
        build_index.build()

    print("\n[3/3] case-based memory (train+dev)")
    splits = load_splits()
    ids = splits["train"] + splits["dev"]
    channel = CaseBasedChannel().fit(load_visits(), load_annotations(), ids)
    joblib.dump(channel, config.CASEBASED_INDEX)
    print(
        f"  fit on {len(channel.blocks)} blocks from {len(ids)} visits, "
        f"{len(channel.known_codes)} distinct codes -> {config.CASEBASED_INDEX.name}"
    )
    print("\ndone.")


if __name__ == "__main__":
    main()
