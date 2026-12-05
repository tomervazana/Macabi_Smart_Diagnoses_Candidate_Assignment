import pytest

from c2d import config
from c2d.data import load_annotations
from c2d.icd.hierarchy import ancestors, category, hierarchical_similarity
from c2d.icd.tabular import parse_tabular

pytestmark = pytest.mark.skipif(
    not config.TABULAR_XML.exists(),
    reason="ICD-10-CM tabular XML not downloaded (run python -m c2d.icd.fetch)",
)


@pytest.fixture(scope="module")
def codes():
    return {c.code: c for c in parse_tabular(config.TABULAR_XML)}


def test_release_has_the_expected_scale(codes):
    billable = [c for c in codes.values() if c.billable]
    assert 70_000 < len(billable) < 80_000


def test_plain_leaf_codes_are_present(codes):
    """Regression: a bug once dropped every leaf that needed no 7th character."""
    for code in ("N39.0", "N63.11", "Z23", "R30.0", "R35.0"):
        assert code in codes, code
        assert codes[code].billable


def test_seventh_character_extensions_are_expanded(codes):
    # the annotations use S53.401A, which only exists once extensions are applied
    assert "S53.401A" in codes
    assert codes["S53.401A"].billable
    assert "initial encounter" in codes["S53.401A"].desc
    # the bare stem is reachable but not reportable
    assert "S53.401" in codes and not codes["S53.401"].billable


def test_seventh_character_padding(codes):
    """A short stem is padded with X before the 7th character."""
    assert "S52.501A" in codes


def test_category_level_codes_are_reachable_but_not_billable(codes):
    for code in ("G35", "I47.1", "I42.0", "R76.8"):
        assert code in codes, code
        assert not codes[code].billable


def test_annotated_codes_are_covered_by_the_release(codes):
    """Only M13.9 is absent: FY2027 deleted it (Polyarthritis is now M13.0)."""
    annotated = {c for a in load_annotations().values() for c in a.union}
    missing = sorted(annotated - set(codes))
    assert missing == ["M13.9"], missing


def test_ancestors_and_similarity():
    assert ancestors("S53.401A")[:2] == ["S53.401", "S53.40"]
    assert category("M25.511") == "M25"
    assert hierarchical_similarity("M25.511", "M25.511") == 1.0
    assert hierarchical_similarity("M25.511", "N39.0") == 0.0
    # a laterality slip must cost much less than the wrong body system
    assert hierarchical_similarity("M25.511", "M25.512") > 0.8


# -- Alphabetic Index ------------------------------------------------------------


@pytest.mark.skipif(
    not config.INDEX_XML.exists(), reason="Alphabetic Index XML not downloaded"
)
def test_alphabetic_index_supplies_clinical_synonyms():
    """The synonyms are what rescue codes whose NMT rendering misses clinical usage."""
    from c2d.icd.alphaindex import parse_index

    idx = parse_index(config.INDEX_XML)
    assert "Septicemia" in idx["A41.9"]          # note says אלח דם, not ספיסיס
    assert any("hemoglobin" in t.lower() for t in idx["D64.9"])
    assert all(len(t) <= 48 for terms in idx.values() for t in terms)


@pytest.mark.skipif(
    not config.INDEX_XML.exists(), reason="Alphabetic Index XML not downloaded"
)
def test_index_term_selection_is_deterministic():
    """Ties were previously broken by set iteration order, so the build varied by run."""
    import subprocess
    import sys

    code = (
        "import json;from c2d import config;from c2d.icd.alphaindex import parse_index;"
        "i=parse_index(config.INDEX_XML);"
        "print(json.dumps([i['A41.9'], i['D64.9'], len(i)]))"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, check=True,
            env={"PYTHONHASHSEED": str(seed), "PATH": ""},
        ).stdout.strip()
        for seed in (1, 2, 3)
    }
    assert len(outs) == 1, outs
