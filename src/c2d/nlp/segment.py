"""Split a Hebrew visit note into problem blocks.

The notes follow a fixed documentation template: every diagnosis is introduced by one
of a closed set of 'problem' openers and is followed (or, less often, preceded) by one
or more 'finding' lines carrying the test result or the clinical assessment. Closing
prose carries no clinical content.

Openers were mined from all 600 notes without using any label
(scripts/mine_openers.py); the role assignment lives in openers.json. Validation: the
number of blocks equals the number of distinct annotated codes on 506/510 visits.

Segmentation is what gives each prediction its evidence span, so it stays explicit and
inspectable rather than learned.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

_SPEC = json.loads((Path(__file__).with_name("openers.json")).read_text(encoding="utf-8"))
# longest-first, so a longer opener wins over any shorter prefix of it
PROBLEM_OPENERS: list[str] = sorted(_SPEC["problem"], key=len, reverse=True)
FINDING_OPENERS: list[str] = sorted(_SPEC["finding"], key=len, reverse=True)
BOILERPLATE: list[str] = sorted(_SPEC["boilerplate"], key=len, reverse=True)


@dataclass
class Line:
    """One clinical line: raw text, the payload after the opener, and its offsets."""

    text: str
    payload: str
    role: str  # 'problem' | 'finding'
    start: int
    end: int


@dataclass
class Block:
    """One documented problem: its complaint line plus any supporting finding lines."""

    problem: Line | None = None
    findings: list[Line] = field(default_factory=list)

    @property
    def lines(self) -> list[Line]:
        return ([self.problem] if self.problem else []) + self.findings

    @property
    def query(self) -> str:
        """Text handed to the retrievers: complaint and findings together.

        Both matter. The complaint carries the symptom and the finding line often names
        the diagnosis outright, so neither alone is enough.
        """
        return " ".join(ln.payload for ln in self.lines if ln.payload)

    @property
    def evidence(self) -> str:
        """Fallback evidence span: the complaint if present, else the first finding."""
        return self.lines[0].payload if self.lines else ""


def _strip_opener(line: str, openers: list[str]) -> tuple[str, str] | None:
    for op in openers:
        if line.startswith(op):
            return op, line[len(op) :].strip(" ,.:;")
    return None


def classify(line: str) -> tuple[str, str]:
    """Return (role, payload) for one note line: problem / finding / boilerplate."""
    if any(line.startswith(b) for b in BOILERPLATE):
        return "boilerplate", ""
    if (hit := _strip_opener(line, PROBLEM_OPENERS)) is not None:
        return "problem", hit[1]
    if (hit := _strip_opener(line, FINDING_OPENERS)) is not None:
        return "finding", hit[1]
    # Unknown opener: treat as a problem statement in its own right rather than drop
    # clinical text, so the segmenter never silently loses content on a note that does
    # not follow the template.
    return "problem", line.strip(" ,.:;")


def segment(note_text: str) -> list[Block]:
    blocks: list[Block] = []
    carried: list[Line] = []  # findings seen before any problem line
    offset = 0
    for raw in note_text.split("\n"):
        start = note_text.find(raw, offset) if raw else offset
        offset = start + len(raw)
        line = raw.strip()
        if not line:
            continue
        role, payload = classify(line)
        if role == "boilerplate":
            continue
        ln = Line(text=line, payload=payload, role=role, start=start, end=start + len(raw))
        if role == "problem":
            blocks.append(Block(problem=ln, findings=carried))
            carried = []
        else:
            if blocks:
                blocks[-1].findings.append(ln)
            else:
                carried.append(ln)  # orphan finding: attach to the next problem block
    if carried:
        if blocks:
            blocks[-1].findings.extend(carried)
        else:
            blocks.append(Block(problem=None, findings=carried))
    return blocks


_NEG = re.compile(r"(אין|ללא|שלילי|שללה|נשלל|לא נמצא|תקין|תקינה|שולל)")


def is_negated(text: str) -> bool:
    """Crude negation cue test, used to damp candidates drawn from negated findings."""
    return bool(_NEG.search(text))
