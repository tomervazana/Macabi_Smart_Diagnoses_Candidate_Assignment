"""Build-time: translate the ICD-10-CM English terminology into Hebrew.

Why translate the *terminology* rather than the note: Galperin et al. (Findings of
ACL 2022) build a translated UMLS dictionary offline and link Hebrew mentions against
it, and BioELX reports that linking *translated mentions* underperforms. ICD
descriptions are well-formed noun phrases that translate cleanly; Hebrew clinical
shorthand does not.

This script is the only part of the system that needs a neural model. Its output
(`artifacts/icd_terms_he.json.gz`) is committed so that the Docker image needs
neither torch nor network access. Re-run it to regenerate:

    python -m c2d.icd.translate_terms

Output: {english_string: hebrew_string} for every unique <desc>, <inclusionTerm>
note and 7th-character <extension> phrase in the tabular XML.
"""
from __future__ import annotations

import gzip
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c2d import config  # noqa: E402

OUT = config.ARTIFACTS / "icd_terms_he.json.gz"
CKPT = config.ARTIFACTS / "_terms_he.ckpt.json"

HEB = re.compile(r"[\u0590-\u05FF]")
LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z0-9'\-\.]*")


def collect_strings(xml_path: Path, include_alpha_index: bool = True) -> list[str]:
    """Every unique English string worth having a Hebrew form for.

    The Alphabetic Index synonyms matter as much as the formal descriptions: NMT gives
    one Hebrew rendering per English string and is inconsistent about translating vs
    transliterating, so several English synonyms per code mean several Hebrew surface
    forms and either convention can match the note.
    """
    root = ET.parse(xml_path).getroot()
    out: set[str] = set()

    def norm(el: ET.Element) -> str:
        return re.sub(r"\s+", " ", "".join(el.itertext())).strip()

    for d in root.iter("desc"):
        if (t := norm(d)):
            out.add(t)
    for holder in root.iter("inclusionTerm"):
        for n in holder.findall("note"):
            if (t := norm(n)):
                out.add(t)
    for holder in root.iter("sevenChrDef"):
        for e in holder.findall("extension"):
            if (t := norm(e)):
                out.add(t)
    if include_alpha_index and config.INDEX_XML.exists():
        from c2d.icd.alphaindex import parse_index

        for terms in parse_index(config.INDEX_XML).values():
            out.update(terms)
    return sorted(out)


def clean(src_en: str, out_he: str) -> str:
    """Strip Marian artifacts from a Hebrew translation.

    Short inputs make opus-mt hallucinate Latin tails ('Dysuria' -> 'דיסוריהworld. kgm').
    Latin runs are dropped unless they also occur in the source (acronyms such as EMG
    or HIV are legitimately carried through).
    """
    keep = {m.group(0).lower() for m in LATIN_RUN.finditer(src_en)}
    out_he = LATIN_RUN.sub(lambda m: m.group(0) if m.group(0).lower() in keep else " ", out_he)
    # collapse degenerate repetition ("x x x x" -> "x x")
    toks, dedup = out_he.split(), []
    for tk in toks:
        if len(dedup) >= 2 and dedup[-1] == tk and dedup[-2] == tk:
            continue
        dedup.append(tk)
    out_he = " ".join(dedup)
    out_he = re.sub(r"\s+", " ", out_he).strip(" ,.;:-\u05be")
    return out_he if HEB.search(out_he) else ""


def main(batch_size: int | None = None) -> None:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    batch_size = batch_size or config.NMT_BATCH
    strings = collect_strings(config.TABULAR_XML)
    done: dict[str, str] = {}
    if CKPT.exists():
        done = json.loads(CKPT.read_text(encoding="utf-8"))
        print(f"resuming from checkpoint with {len(done)} strings")
    todo = [s for s in strings if s not in done]
    # length-sorted batching keeps padding (and therefore runtime) down
    todo.sort(key=len)
    print(f"{len(strings)} unique strings, {len(todo)} to translate, batch={batch_size}")

    tok = AutoTokenizer.from_pretrained(config.NMT_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(config.NMT_MODEL)
    model.eval()

    t0 = time.time()
    for i in range(0, len(todo), batch_size):
        batch = todo[i : i + batch_size]
        with torch.no_grad():
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=96)
            gen = model.generate(**enc, num_beams=1, max_new_tokens=96)
        for src, he in zip(batch, tok.batch_decode(gen, skip_special_tokens=True)):
            done[src] = clean(src, he)
        n = i + len(batch)
        if (i // batch_size) % 25 == 0 or n >= len(todo):
            rate = n / max(time.time() - t0, 1e-9)
            eta = (len(todo) - n) / max(rate, 1e-9) / 60
            print(f"  {n}/{len(todo)}  {rate:.0f}/s  eta {eta:.1f} min", flush=True)
            CKPT.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")

    with gzip.open(OUT, "wt", encoding="utf-8") as fh:
        json.dump(done, fh, ensure_ascii=False)
    empty = sum(1 for v in done.values() if not v)
    print(f"wrote {OUT} ({OUT.stat().st_size/1e6:.1f} MB), {len(done)} entries, {empty} empty")
    CKPT.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
