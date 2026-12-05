"""Parse the ICD-10-CM Alphabetic Index into extra English surface forms per code.

The Tabular List gives each code one formal description. The Alphabetic Index gives the
terms a clinician would actually reach for, and that matters here more than usual:
machine translation produces exactly one Hebrew rendering per English string, and it is
inconsistent about whether to translate or transliterate. It rendered 'Sepsis' as the
transliterated 'ספיסיס' while the notes say the native 'אלח דם', and conversely rendered
'contact dermatitis' natively as 'דלקת עור' while the notes say 'דרמטיטיס'. Several
English synonyms per code give several Hebrew surface forms, so either convention lands.

This is the 'extend the dictionary' step in Galperin et al. (Findings of ACL 2022).

Entries are stored inverted-form-first as the index writes them ('Abdomen, abdominal' +
'acute'), reassembled nearest-term-first so the phrase reads naturally.
"""
from __future__ import annotations

import collections
import re
import xml.etree.ElementTree as ET
from pathlib import Path

#: index entries longer than this are nearly always over-qualified anatomy paths that
#: add noise rather than a usable synonym
MAX_PHRASE_CHARS = 48
MAX_TERMS_PER_CODE = 8


def _title(el: ET.Element) -> str:
    """The term's own title, with the <nemod> parenthetical dropped."""
    node = el.find("title")
    if node is None:
        return ""
    parts = [node.text or ""]
    for child in node:
        if child.tag != "nemod":
            parts.append("".join(child.itertext()))
        parts.append(child.tail or "")
    return re.sub(r"\s+", " ", "".join(parts)).strip(" ,;")


def _clean(phrase: str) -> str:
    # the index inverts for alphabetisation ('Abdomen, abdominal'); keep the head only
    phrase = re.sub(r"\s+", " ", phrase).strip(" ,;")
    return phrase


def parse_index(xml_path: Path) -> dict[str, list[str]]:
    """code -> alternative English terms, most specific first."""
    root = ET.parse(xml_path).getroot()
    out: dict[str, set[str]] = collections.defaultdict(set)

    def walk(el: ET.Element, chain: list[str]) -> None:
        title = _title(el)
        here = chain + [title] if title else chain
        for code_el in el.findall("code"):
            code = (code_el.text or "").strip().rstrip("-")
            if not code:
                continue
            # nearest term first reads as a phrase: ['Abdomen', 'acute'] -> 'acute Abdomen'
            phrase = _clean(" ".join(reversed(here)))
            if phrase and len(phrase) <= MAX_PHRASE_CHARS:
                out[code].add(phrase)
        for sub in el.findall("term"):
            walk(sub, here)

    for letter in root.findall("letter"):
        for main in letter.findall("mainTerm"):
            walk(main, [])

    # (len, term) not len alone: ties would otherwise break on set iteration order,
    # which varies with PYTHONHASHSEED and made the built index non-reproducible
    return {
        code: sorted(terms, key=lambda t: (len(t), t))[:MAX_TERMS_PER_CODE]
        for code, terms in sorted(out.items())
    }


if __name__ == "__main__":
    from c2d import config

    idx = parse_index(config.INDEX_XML)
    terms = {t for v in idx.values() for t in v}
    print(f"codes with index terms: {len(idx)}")
    print(f"unique index phrases:   {len(terms)}")
    for code in ("A41.9", "L25.9", "N39.0", "E29.1", "D64.9"):
        print(f"  {code}: {idx.get(code)}")
