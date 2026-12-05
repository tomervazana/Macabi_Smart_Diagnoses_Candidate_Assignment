"""Loading the provided CSVs."""
from __future__ import annotations

import collections
import csv
from dataclasses import dataclass, field

from c2d import config


@dataclass
class Visit:
    visit_id: str
    note_text: str
    age: int | None = None
    sex: str = ""
    physician_specialty: str = ""
    encounter_type: str = ""
    visit_type: str = ""
    care_setting: str = ""
    patient_id: str = ""
    visit_date: str = ""


@dataclass
class Annotation:
    """The three physicians' codes for one visit, plus the derived reference sets.

    There is no single gold label, so every reference definition is kept available and
    the evaluation reports all of them side by side.
    """

    visit_id: str
    by_annotator: dict[str, list[str]] = field(default_factory=dict)

    @property
    def union(self) -> set[str]:
        return {c for codes in self.by_annotator.values() for c in codes}

    @property
    def majority(self) -> set[str]:
        n = collections.Counter(c for codes in self.by_annotator.values() for c in set(codes))
        return {c for c, k in n.items() if k >= 2}

    @property
    def strict(self) -> set[str]:
        sets = [set(c) for c in self.by_annotator.values()]
        return set.intersection(*sets) if sets else set()

    @property
    def primary(self) -> str | None:
        """The rank-1 code, identical across all three annotators on 510/510 visits."""
        firsts = [codes[0] for codes in self.by_annotator.values() if codes]
        return collections.Counter(firsts).most_common(1)[0][0] if firsts else None

    def reference(self, kind: str) -> set[str]:
        return {"union": self.union, "majority": self.majority, "strict": self.strict}[kind]


def load_visits(path=None) -> dict[str, Visit]:
    path = path or config.VISITS_CSV
    out: dict[str, Visit] = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            age = (row.get("age") or "").strip()
            out[row["visit_id"]] = Visit(
                visit_id=row["visit_id"],
                note_text=row["note_text"],
                age=int(age) if age.isdigit() else None,
                sex=row.get("sex", ""),
                physician_specialty=row.get("physician_specialty", ""),
                encounter_type=row.get("encounter_type", ""),
                visit_type=row.get("visit_type", ""),
                care_setting=row.get("care_setting", ""),
                patient_id=row.get("patient_id", ""),
                visit_date=row.get("visit_date", ""),
            )
    return out


def load_annotations(path=None) -> dict[str, Annotation]:
    path = path or config.ANNOTATIONS_CSV
    ranked: dict[str, dict[str, list[tuple[int, str]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            ranked[row["visit_id"]][row["annotator_id"]].append(
                (int(row["annotation_rank"]), row["icd10cm_code"])
            )
    return {
        vid: Annotation(
            visit_id=vid,
            by_annotator={a: [c for _, c in sorted(v)] for a, v in per.items()},
        )
        for vid, per in ranked.items()
    }
