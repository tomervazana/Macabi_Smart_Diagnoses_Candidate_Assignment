"""FastAPI inference service.

Runs fully offline: the terminology index and the case memory are built artifacts and
nothing in the request path touches the network.
"""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from c2d import config
from c2d.data import Visit
from c2d.nlp.segment import segment
from c2d.predict import Predictor

app = FastAPI(
    title="ClinicalNote2Diagnoses",
    version="0.1.0",
    description=(
        "Suggests ICD-10-CM diagnosis codes for a Hebrew clinical visit note, with a "
        "score and the supporting evidence span from the note."
    ),
)


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    return Predictor.load()


class VisitIn(BaseModel):
    note_text: str = Field(..., description="Hebrew clinical note text")
    visit_id: str = Field("", description="Optional identifier, echoed back")
    age: int | None = None
    sex: str = ""
    physician_specialty: str = ""
    encounter_type: str = ""
    visit_type: str = ""
    care_setting: str = ""

    def to_visit(self) -> Visit:
        return Visit(
            visit_id=self.visit_id or "UNKNOWN",
            note_text=self.note_text,
            age=self.age,
            sex=self.sex,
            physician_specialty=self.physician_specialty,
            encounter_type=self.encounter_type,
            visit_type=self.visit_type,
            care_setting=self.care_setting,
        )


class BatchIn(BaseModel):
    visits: list[VisitIn]


@app.get("/health")
def health() -> dict:
    p = get_predictor()
    return {
        "status": "ok",
        "terminology_codes": len(p.terminology.index.codes) if p.terminology else 0,
        "casebased_blocks": len(p.casebased.blocks) if p.casebased else 0,
        "calibrated": p.calibrator.is_fit,
    }


@app.get("/version")
def version() -> dict:
    """Which ICD-10-CM release and which model configuration produced these answers."""
    p = get_predictor()
    return {
        "service_version": "0.1.0",
        "icd10cm_release": config.ICD_RELEASE,
        "icd10cm_effective": config.ICD_EFFECTIVE,
        "icd10cm_source": config.ICD_ZIP_URL,
        "fusion_params": p.params.__dict__,
        "dense_channel_enabled": config.DENSE_ENABLED,
    }


@app.post("/predict")
def predict(payload: VisitIn, detail: bool = False) -> dict:
    """Suggest codes for one visit.

    Pass `?detail=true` to include channel provenance and the matched terminology term
    alongside the minimal {code, score, evidence} contract.
    """
    if not payload.note_text.strip():
        raise HTTPException(status_code=422, detail="note_text is empty")
    return get_predictor().predict(payload.to_visit(), include_detail=detail)


@app.post("/predict/batch")
def predict_batch(payload: BatchIn, detail: bool = False) -> dict:
    if not payload.visits:
        raise HTTPException(status_code=422, detail="visits is empty")
    p = get_predictor()
    return {
        "results": [p.predict(v.to_visit(), include_detail=detail) for v in payload.visits]
    }


@app.post("/segment")
def segment_note(payload: VisitIn) -> dict:
    """Expose the segmentation on its own -- it is what produces the evidence spans."""
    blocks = segment(payload.note_text)
    return {
        "visit_id": payload.visit_id or "UNKNOWN",
        "blocks": [
            {
                "problem": b.problem.payload if b.problem else None,
                "findings": [f.payload for f in b.findings],
                "query": b.query,
            }
            for b in blocks
        ],
    }
