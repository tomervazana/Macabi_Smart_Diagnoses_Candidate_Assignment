"""Parse the ICD-10-CM Tabular List XML into assignable codes with surface forms.

Produces, for every *assignable* code (a leaf of the tabular tree, with 7th-character
extensions expanded):

    code             e.g. "S53.401A"
    desc             the leaf description, with the extension phrase appended
    ancestors        ancestor descriptions, nearest first (context for retrieval)
    inclusion_terms  <inclusionTerm> notes on the leaf and on its ancestors
    chapter          chapter number, e.g. "19"
    chapter_desc     chapter title

Only leaves are assignable; ancestor titles are kept as retrieval *context* for the
leaf rather than as candidates of their own.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class IcdCode:
    code: str
    desc: str
    ancestors: list[str] = field(default_factory=list)
    inclusion_terms: list[str] = field(default_factory=list)
    chapter: str = ""
    chapter_desc: str = ""
    #: True for a leaf of the tabular tree with no outstanding 7th character, i.e. a
    #: code that may actually be reported. Internal nodes are indexed too but marked
    #: False: the physician annotations themselves use six such category-level codes,
    #: so they have to stay reachable even though a coder should prefer a leaf.
    billable: bool = True
    #: for a 7th-character code, the parts its description was composed from, so the
    #: Hebrew side can be composed the same way instead of needing the joined string
    base_desc: str = ""
    extension_phrase: str = ""

    @property
    def category(self) -> str:
        """3-character category, e.g. 'S53' -- used for hierarchical partial credit."""
        return self.code[:3]


def _text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    # <desc> can contain nested markup (e.g. <nemod>); itertext flattens it.
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def _notes(diag: ET.Element, tag: str) -> list[str]:
    out = []
    for holder in diag.findall(tag):
        for note in holder.findall("note"):
            t = _text(note)
            if t:
                out.append(t)
    return out


def _seven_char_defs(el: ET.Element) -> list[tuple[str, str]]:
    """Return [(char, phrase)] from a <sevenChrDef> directly under `el`, if any."""
    holder = el.find("sevenChrDef")
    if holder is None:
        return []
    return [
        (ext.get("char", ""), _text(ext))
        for ext in holder.findall("extension")
        if ext.get("char")
    ]


def _expand_seventh(code: str, extensions: list[tuple[str, str]], desc: str):
    """Yield (code, desc, extension_phrase) for a code requiring a 7th character.

    ICD-10-CM pads the code with 'X' up to 6 characters before the 7th character is
    appended, so e.g. S52.5 -> S52.5XXA and S53.401 -> S53.401A.
    """
    stem = code.replace(".", "")
    if not extensions or len(stem) >= 7:
        # no 7th character applies, or the code already has one
        yield code, desc, ""
        return
    pad = "X" * (6 - len(stem))
    for char, phrase in extensions:
        full = stem + pad + char
        dotted = full[:3] + "." + full[3:]
        yield dotted, (f"{desc}, {phrase}" if phrase else desc), phrase


def parse_tabular(xml_path: Path) -> list[IcdCode]:
    root = ET.parse(xml_path).getroot()
    codes: list[IcdCode] = []

    def walk(
        diag: ET.Element,
        ancestors: list[str],
        inherited_inclusions: list[str],
        inherited_seven: list[tuple[str, str]],
        chapter: str,
        chapter_desc: str,
    ) -> None:
        name = _text(diag.find("name"))
        desc = _text(diag.find("desc"))
        inclusions = inherited_inclusions + _notes(diag, "inclusionTerm")
        # A <sevenChrDef> at this level overrides any inherited one for the subtree.
        seven = _seven_char_defs(diag) or inherited_seven
        children = diag.findall("diag")

        def emit(code: str, full_desc: str, billable: bool, phrase: str = "") -> None:
            codes.append(
                IcdCode(
                    code=code,
                    desc=full_desc,
                    ancestors=ancestors,
                    inclusion_terms=inclusions,
                    chapter=chapter,
                    chapter_desc=chapter_desc,
                    billable=billable,
                    base_desc=desc,
                    extension_phrase=phrase,
                )
            )

        if children:
            emit(name, desc, billable=False)  # internal node: reachable, not reportable
            nxt = [desc] + ancestors if desc else ancestors
            for child in children:
                walk(child, nxt, inclusions, seven, chapter, chapter_desc)
            return

        expanded = list(_expand_seventh(name, seven, desc))
        if len(expanded) > 1 or expanded[0][0] != name:
            # the bare stem is not reportable on its own, only its extensions are
            emit(name, desc, billable=False)
        for code, full_desc, phrase in expanded:
            emit(code, full_desc, billable=True, phrase=phrase)

    for chapter_el in root.findall("chapter"):
        chapter = _text(chapter_el.find("name"))
        chapter_desc = _text(chapter_el.find("desc"))
        for section in chapter_el.findall("section"):
            section_desc = _text(section.find("desc"))
            section_seven = _seven_char_defs(section)
            section_inclusions = _notes(section, "inclusionTerm")
            for diag in section.findall("diag"):
                walk(
                    diag,
                    [section_desc] if section_desc else [],
                    section_inclusions,
                    section_seven,
                    chapter,
                    chapter_desc,
                )
    return codes


if __name__ == "__main__":  # quick manual check
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from c2d import config

    cs = parse_tabular(config.TABULAR_XML)
    n_bill = sum(c.billable for c in cs)
    print(f"codes: {len(cs)} total, {n_bill} billable, {len(cs)-n_bill} category-level")
    by = {c.code: c for c in cs}
    for probe in ("S53.401A", "N39.0", "N63.11", "E08.3211", "Z23", "G35", "I47.1", "M13.9"):
        c = by.get(probe)
        tag = "" if c is None else ("" if c.billable else "  [category-level]")
        print(f"  {probe:>10} -> {(c.desc[:60] if c else 'MISSING')}{tag}")
