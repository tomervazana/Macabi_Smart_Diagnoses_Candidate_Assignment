"""Rule out codes that the patient's sex or age makes impossible.

Motivation from a real failure: the assignment's own urinary example, documented for a
34-year-old woman, retrieved N41.0 (acute prostatitis). The score was low, but offering
an anatomically impossible code at all is the most damaging error a coding assistant can
make, and it is cheap to prevent.

ICD-10-CM does not carry sex or age edits in the Tabular List XML -- CMS publishes those
separately in the Medicare Code Editor -- so this is a deliberately small, auditable
keyword and code-range rule rather than a complete implementation. It only ever fires
when the metadata is actually supplied.
"""
from __future__ import annotations

import re

MALE_ONLY_PATTERN = re.compile(
    r"\b(prostat|testic|testis|scrotum|scrotal|penis|penile|epididym|"
    r"spermato|vas deferens|male genital|prepuce|phimosis)", re.I
)
FEMALE_ONLY_PATTERN = re.compile(
    r"\b(ovar|uter|cervix|cervical neoplasia|vagina|vulva|endometri|"
    r"fallopian|menstrua|menopaus|pregnan|obstetric|puerper|placenta|"
    r"breast.*female|female genital|salping)", re.I
)
#: whole chapters/blocks that are sex specific
MALE_ONLY_RANGES = (("N40", "N53"),)
FEMALE_ONLY_RANGES = (("N70", "N98"), ("O00", "O9A"), ("Z34", "Z34"))

#: perinatal and congenital chapters
NEWBORN_PREFIX = ("P",)
NEWBORN_MAX_AGE = 1


def _in_range(code: str, ranges) -> bool:
    cat = code.split(".")[0][:3]
    return any(lo <= cat <= hi for lo, hi in ranges)


def implausible(code: str, description: str, sex: str = "", age: int | None = None) -> bool:
    """True if this code cannot apply to this patient."""
    s = (sex or "").strip().upper()[:1]
    if s == "F":
        if _in_range(code, MALE_ONLY_RANGES) or MALE_ONLY_PATTERN.search(description):
            return True
    elif s == "M":
        if _in_range(code, FEMALE_ONLY_RANGES) or FEMALE_ONLY_PATTERN.search(description):
            return True
    if age is not None and age > NEWBORN_MAX_AGE and code[:1] in NEWBORN_PREFIX:
        return True
    return False
