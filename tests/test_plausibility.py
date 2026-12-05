"""Sex/age plausibility gating.

Regression test for a real failure: the assignment's own urinary example, documented for
a 34-year-old woman, retrieved N41.0 (acute prostatitis).
"""
import pytest

from c2d.nlp.plausibility import implausible


@pytest.mark.parametrize(
    "code,description,sex,age,expected",
    [
        ("N41.0", "Acute prostatitis", "F", 34, True),
        ("N41.0", "Acute prostatitis", "M", 34, False),
        ("N40.0", "Benign prostatic hyperplasia", "F", 70, True),
        ("N39.0", "Urinary tract infection, site not specified", "F", 34, False),
        ("O80", "Encounter for full-term uncomplicated delivery", "M", 30, True),
        ("N63.11", "Unspecified lump in the right breast, upper outer quadrant", "F", 30, False),
        ("P92.9", "Feeding problem of newborn, unspecified", "F", 40, True),
        ("P92.9", "Feeding problem of newborn, unspecified", "F", 0, False),
    ],
)
def test_implausible_cases(code, description, sex, age, expected):
    assert implausible(code, description, sex, age) is expected


def test_nothing_is_filtered_without_metadata():
    """The rules must never fire on absent metadata."""
    for code, desc in [("N41.0", "Acute prostatitis"), ("O80", "Delivery"), ("P92.9", "Newborn")]:
        assert implausible(code, desc, "", None) is False


def test_prostatitis_is_not_offered_to_a_female_patient():
    from c2d import config

    if not config.TERMINOLOGY_INDEX.exists():
        pytest.skip("terminology index not built")
    from c2d.data import Visit
    from c2d.predict import Predictor

    note = (
        "ביקור מרפאתי. בת 34.\n"
        "סיבת הפנייה: מזה יומיים צריבה ותכיפות במתן שתן.\n"
        "בבדיקה: רגישות סופרה-פובית קלה."
    )
    result = Predictor.load().predict(
        Visit(visit_id="T1", note_text=note, sex="F", age=34), include_detail=True
    )
    assert "N41.0" not in [p["code"] for p in result["predictions"]]
