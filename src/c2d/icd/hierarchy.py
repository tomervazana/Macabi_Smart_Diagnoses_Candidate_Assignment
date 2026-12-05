"""ICD-10-CM hierarchy helpers, used for scoring and for partial-credit metrics."""
from __future__ import annotations


def category(code: str) -> str:
    """3-character category, e.g. 'M25.511' -> 'M25'."""
    return code.split(".")[0][:3]


def chapter_letter(code: str) -> str:
    return code[:1].upper() if code else ""


def ancestors(code: str) -> list[str]:
    """Progressively shorter code prefixes, nearest first.

    'S53.401A' -> ['S53.401', 'S53.40', 'S53.4', 'S53']
    """
    stem = code.replace(".", "")
    out = []
    for n in range(len(stem) - 1, 2, -1):
        trimmed = stem[:n]
        out.append(trimmed if len(trimmed) <= 3 else trimmed[:3] + "." + trimmed[3:])
    return out


def shared_prefix_len(a: str, b: str) -> int:
    sa, sb = a.replace(".", ""), b.replace(".", "")
    n = 0
    for ca, cb in zip(sa, sb):
        if ca != cb:
            break
        n += 1
    return n


def hierarchical_similarity(a: str, b: str) -> float:
    """Partial credit in [0,1] for two codes, by shared prefix depth.

    Separates 'wrong body system' (0.0) from 'right concept, wrong laterality or
    specificity' (close to 1.0), which is the near-miss the annotations care about.
    """
    if a == b:
        return 1.0
    sa, sb = a.replace(".", ""), b.replace(".", "")
    shared = shared_prefix_len(a, b)
    if shared < 3:  # different category entirely
        return 0.0
    return shared / max(len(sa), len(sb))
