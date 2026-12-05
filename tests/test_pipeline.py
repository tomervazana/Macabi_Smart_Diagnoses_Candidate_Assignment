"""End-to-end checks: alignment, splits, the API contract."""
from __future__ import annotations

import collections

import pytest

from c2d import config
from c2d.data import load_annotations, load_visits
from c2d.evaluation.metrics import Aggregate, Calibration, hierarchical_prf
from c2d.evaluation.splits import load_splits
from c2d.retrieve.casebased import CaseBasedChannel, align_blocks


@pytest.fixture(scope="module")
def corpus():
    return load_visits(), load_annotations()


# -- splits ----------------------------------------------------------------------


def test_splits_partition_the_annotated_visits(corpus):
    _, annotations = corpus
    splits = load_splits()
    ids = [v for part in splits.values() for v in part]
    assert len(ids) == len(set(ids)) == len(annotations)
    assert set(ids) == set(annotations)


def test_splits_are_deterministic():
    assert load_splits() == load_splits()


# -- block-to-code alignment -----------------------------------------------------


def test_alignment_is_label_consistent(corpus):
    """The same problem phrase must always map to the same code under rank alignment.

    This is what justifies treating block i as the rank-(i+1) code; a wrong alignment
    collapses to about 9% purity.
    """
    visits, annotations = corpus
    phrase2codes = collections.defaultdict(set)
    for vid, ann in annotations.items():
        for block, code, _ in align_blocks(visits[vid], ann):
            phrase2codes[block.query].add(code)
    repeated = {p: c for p, c in phrase2codes.items() if p}
    impure = {p: c for p, c in repeated.items() if len(c) > 1}
    assert not impure, list(impure.items())[:5]


def test_agreement_weight_is_a_fraction(corpus):
    visits, annotations = corpus
    for vid in list(annotations)[:50]:
        for _, _, agreement in align_blocks(visits[vid], annotations[vid]):
            assert 0.0 < agreement <= 1.0


# -- case-based channel ----------------------------------------------------------


def test_casebased_recovers_a_memorised_phrase(corpus):
    visits, annotations = corpus
    splits = load_splits()
    channel = CaseBasedChannel().fit(visits, annotations, splits["train"])
    assert channel.is_fit
    train_vid = splits["train"][0]
    block, code, _ = align_blocks(visits[train_vid], annotations[train_vid])[0]
    top = channel.candidates(block, top_k=3)
    assert top and top[0].code == code


def test_casebased_returns_nothing_before_fitting():
    from c2d.nlp.segment import segment

    channel = CaseBasedChannel()
    assert not channel.is_fit
    assert channel.candidates(segment("סיבת הפנייה: כאב ראש")[0]) == []


# -- metrics ---------------------------------------------------------------------


def test_aggregate_on_a_perfect_prediction():
    agg = Aggregate()
    agg.add(["A01.1"], {"A01.1"}, {"A01.1"}, primary="A01.1")
    s = agg.summary()
    assert s["micro_f1"] == 1.0 and s["exact_set_match"] == 1.0 and s["primary_top1"] == 1.0


def test_hierarchical_credit_beats_exact_f1_on_a_near_miss():
    exact = Aggregate()
    exact.add(["M25.512"], {"M25.512"}, {"M25.511"})
    s = exact.summary()
    assert s["micro_f1"] == 0.0
    assert s["hierarchical_f1"] > 0.8
    assert hierarchical_prf({"M25.512"}, {"M25.511"})[2] > 0.8


def test_calibration_is_perfect_when_scores_match_outcomes():
    cal = Calibration()
    for _ in range(50):
        cal.add(1.0, True)
        cal.add(0.0, False)
    assert cal.brier == 0.0
    assert cal.expected_calibration_error == 0.0


# -- API -------------------------------------------------------------------------

needs_artifacts = pytest.mark.skipif(
    not config.TERMINOLOGY_INDEX.exists(),
    reason="terminology index not built (run python scripts/build_artifacts.py)",
)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from c2d.api import app

    return TestClient(app)


@needs_artifacts
def test_health_and_version(client):
    assert client.get("/health").json()["status"] == "ok"
    v = client.get("/version").json()
    assert v["icd10cm_release"] == "FY2027"
    assert v["icd10cm_effective"] == "2026-10-01"


@needs_artifacts
def test_predict_returns_the_required_contract(client, corpus):
    visits, _ = corpus
    r = client.post("/predict", json={"visit_id": "V0001", "note_text": visits["V0001"].note_text})
    assert r.status_code == 200
    body = r.json()
    assert body["visit_id"] == "V0001"
    assert body["predictions"], "expected at least one suggestion"
    for p in body["predictions"]:
        assert set(p) == {"code", "score", "evidence"}
        assert 0.0 <= p["score"] <= 1.0
        assert p["evidence"] and p["evidence"] in visits["V0001"].note_text


@needs_artifacts
def test_predict_rejects_an_empty_note(client):
    assert client.post("/predict", json={"note_text": "   "}).status_code == 422


@needs_artifacts
def test_segment_endpoint(client, corpus):
    visits, _ = corpus
    body = client.post("/segment", json={"note_text": visits["V0002"].note_text}).json()
    assert len(body["blocks"]) == 3
