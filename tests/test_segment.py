import collections

import pytest

from c2d.data import load_annotations, load_visits
from c2d.nlp.segment import (
    FINDING_OPENERS,
    PROBLEM_OPENERS,
    classify,
    is_negated,
    segment,
)


@pytest.fixture(scope="module")
def corpus():
    return load_visits(), load_annotations()


def test_problem_and_finding_openers_are_disjoint():
    assert not set(PROBLEM_OPENERS) & set(FINDING_OPENERS)


def test_classify_roles():
    assert classify("סיבת הפנייה: כאב ראש")[0] == "problem"
    assert classify("בבדיקה: לחץ דם תקין")[0] == "finding"
    assert classify("סוכם על תוכנית טיפול ומעקב בהתאם לבעיות שנדונו בביקור.")[0] == "boilerplate"


def test_opener_is_stripped_from_payload():
    role, payload = classify("סיבת הפנייה: כאב ראש")
    assert role == "problem"
    assert payload == "כאב ראש"
    assert "סיבת הפנייה" not in payload


def test_multi_problem_note_splits_into_blocks(corpus):
    visits, _ = corpus
    blocks = segment(visits["V0002"].note_text)
    assert len(blocks) == 3
    assert all(b.problem is not None for b in blocks)
    assert all(b.findings for b in blocks)
    # the query must carry both the complaint and the finding
    assert "EMG" in blocks[0].query
    assert "נימול" in blocks[0].query


def test_leading_finding_merges_into_the_following_block(corpus):
    """V0004 documents the finding before the complaint; it is still one problem."""
    visits, _ = corpus
    blocks = segment(visits["V0004"].note_text)
    assert len(blocks) == 1
    assert "חיסון" in blocks[0].query
    assert any("מחלת חום" in f.payload for f in blocks[0].findings)


def test_offsets_point_back_into_the_note(corpus):
    visits, _ = corpus
    note = visits["V0001"].note_text
    for block in segment(note):
        for line in block.lines:
            assert note[line.start : line.end].strip() == line.text


def test_boilerplate_only_note_yields_no_blocks():
    assert segment("ביקור מרפאתי. בת 30.\nסוכם על תוכנית טיפול ומעקב בהתאם.") == []


def test_unknown_opener_is_kept_as_a_problem():
    blocks = segment("שורה חדשה לגמרי שאינה בתבנית")
    assert len(blocks) == 1 and blocks[0].problem is not None


def test_block_count_matches_annotation_count_on_the_corpus(corpus):
    """The template guarantee the whole pipeline leans on."""
    visits, annotations = corpus
    agree = collections.Counter()
    for vid, ann in annotations.items():
        agree[len(segment(visits[vid].note_text)) == len(ann.union)] += 1
    assert agree[True] / sum(agree.values()) > 0.98


def test_negation_cues():
    assert is_negated("אין מחלת חום פעילה בבדיקה")
    assert is_negated("צילום ללא שבר")
    assert not is_negated("כאב ונפיחות במרפק ימין")
