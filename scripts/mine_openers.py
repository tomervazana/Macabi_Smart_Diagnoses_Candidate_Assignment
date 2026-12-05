"""Mine the template line-openers from all 600 notes (label-free, so no leakage).

Two kinds of opener occur in the data:
  * explicit labels ending in ':'  e.g. 'סיבת הפנייה:'
  * bare phrasal leads            e.g. 'בהפניה מתוארת תמונה של'
The second kind is found by looking for the longest word-prefix shared by enough
distinct notes. Output is a frequency-ranked list for a human to assign roles to.
"""
from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from c2d import config

MIN_NOTES = 8
MAX_WORDS = 7


def lines() -> list[str]:
    out = []
    with open(config.VISITS_CSV, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            out += [ln.strip() for ln in row["note_text"].split("\n") if ln.strip()]
    return out


def main() -> None:
    all_lines = lines()
    print(f"{len(all_lines)} content lines\n")

    labelled = collections.Counter()
    bare = []
    for ln in all_lines:
        head, sep, _ = ln.partition(":")
        if sep and len(head) <= 45:
            labelled[head + ":"] += 1
        else:
            bare.append(ln)

    # frequent word-prefixes among the unlabelled lines
    pref = collections.Counter()
    for ln in bare:
        words = ln.split()
        for k in range(1, min(MAX_WORDS, len(words)) + 1):
            pref[" ".join(words[:k])] += 1
    # keep the longest prefix that still clears the threshold and is not a mere
    # extension of an equally-frequent shorter one
    kept = {}
    for p, c in pref.items():
        if c < MIN_NOTES:
            continue
        parent = " ".join(p.split()[:-1])
        if parent and pref.get(parent, 0) == c:
            kept.pop(parent, None)
        kept[p] = c
    kept = {p: c for p, c in kept.items() if not any(q != p and q.startswith(p + " ") and kept[q] == c for q in kept)}

    print("=== LABELLED openers (end with ':') ===")
    for p, c in labelled.most_common():
        print(f"{c:4d}  {p}")
    print("\n=== BARE phrasal leads ===")
    for p, c in sorted(kept.items(), key=lambda kv: -kv[1]):
        print(f"{c:4d}  {p}")

    covered = sum(1 for ln in all_lines if ln.partition(':')[1] and len(ln.partition(':')[0]) <= 45)
    covered += sum(1 for ln in bare if any(ln.startswith(p) for p in kept))
    print(f"\ncoverage: {covered}/{len(all_lines)} lines ({covered/len(all_lines):.1%})")


if __name__ == "__main__":
    main()
