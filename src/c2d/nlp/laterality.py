"""Laterality agreement between a Hebrew note line and an ICD-10-CM description.

ICD-10-CM encodes side in the code itself, so N63.11 (right breast) and N63.21 (left
breast) differ by one digit and read almost identically to a lexical matcher. Without
this check the retriever happily returns the wrong side, which is the single most
visible error class in a coding assistant.
"""
from __future__ import annotations

import re

RIGHT = "right"
LEFT = "left"
BILATERAL = "bilateral"

_HE_RIGHT = re.compile(r"(ימין|ימנית|הימני|ימני)")
_HE_LEFT = re.compile(r"(שמאל|שמאלית|השמאלי|שמאלי)")
_HE_BILATERAL = re.compile(r"(דו[\-\s]?צדדי|שתי העיניים|בשתי|שני הצדדים|דוצדדי)")

_EN_RIGHT = re.compile(r"\bright\b", re.I)
_EN_LEFT = re.compile(r"\bleft\b", re.I)
_EN_BILATERAL = re.compile(r"\bbilateral\b", re.I)


def hebrew_side(text: str) -> str | None:
    if _HE_BILATERAL.search(text):
        return BILATERAL
    has_r, has_l = bool(_HE_RIGHT.search(text)), bool(_HE_LEFT.search(text))
    if has_r and has_l:
        return BILATERAL
    if has_r:
        return RIGHT
    if has_l:
        return LEFT
    return None


def english_side(text: str) -> str | None:
    if _EN_BILATERAL.search(text):
        return BILATERAL
    has_r, has_l = bool(_EN_RIGHT.search(text)), bool(_EN_LEFT.search(text))
    if has_r and has_l:
        return BILATERAL
    if has_r:
        return RIGHT
    if has_l:
        return LEFT
    return None


def agreement(note_text: str, code_description: str) -> float:
    """Multiplier in (0, 1.2] for how well the sides agree.

    Returns 1.0 whenever either side is unstated, so unspecified-laterality codes are
    never punished for being unspecified.
    """
    note, code = hebrew_side(note_text), english_side(code_description)
    if note is None or code is None:
        return 1.0
    if note == code:
        return 1.2
    return 0.45
