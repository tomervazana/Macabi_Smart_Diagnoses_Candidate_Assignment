"""Central paths, ICD release pinning and tunables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("C2D_ROOT", Path(__file__).resolve().parents[2]))

TASK_DIR = Path(os.environ.get("C2D_TASK_DIR", ROOT / "Task"))
VISITS_CSV = TASK_DIR / "visits.csv"
ANNOTATIONS_CSV = TASK_DIR / "physician_annotations.csv"

DATA_RAW = Path(os.environ.get("C2D_DATA_RAW", ROOT / "data" / "raw"))
ARTIFACTS = Path(os.environ.get("C2D_ARTIFACTS", ROOT / "artifacts"))
REPORTS = Path(os.environ.get("C2D_REPORTS", ROOT / "reports"))

# --- ICD-10-CM release (documented in the README) -------------------------------
# FY2027, effective 2026-10-01. Matches the visit_date range (Oct 2026 - Sep 2027).
ICD_RELEASE = "FY2027"
ICD_EFFECTIVE = "2026-10-01"
ICD_ZIP_URL = (
    "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/ICD10CM/2027/"
    "icd10cm-table-and-index-2027.zip"
)
ICD_ZIP = DATA_RAW / "icd10cm-table-and-index-2027.zip"
TABULAR_XML = DATA_RAW / "icd10cm-tabular_-2027.xml"
INDEX_XML = DATA_RAW / "icd10cm-index-2027.xml"

# --- built artifacts ------------------------------------------------------------
CODES_JSON = ARTIFACTS / "icd_codes.json"          # assignable codes + english surface forms
HEB_TERMS_JSON = ARTIFACTS / "icd_terms_he.json"   # code -> hebrew surface forms
TERMINOLOGY_INDEX = ARTIFACTS / "terminology_index.joblib"
CASEBASED_INDEX = ARTIFACTS / "casebased_index.joblib"
FUSION_PARAMS = ARTIFACTS / "fusion_params.json"
SPLITS_JSON = Path(__file__).resolve().parent / "evaluation" / "splits.json"

# --- translation (build time only) ----------------------------------------------
NMT_MODEL = os.environ.get("C2D_NMT_MODEL", "Helsinki-NLP/opus-mt-en-he")
NMT_BATCH = int(os.environ.get("C2D_NMT_BATCH", "64"))

# --- optional dense channel (off by default; see APPROACH.md) -------------------
DENSE_ENABLED = os.environ.get("C2D_DENSE", "0") == "1"
DENSE_MODEL = os.environ.get(
    "C2D_DENSE_MODEL", "cambridgeltl/SapBERT-UMLS-2020AB-all-lang-from-XLMR"
)

# --- retrieval / scoring tunables ----------------------------------------------
CAND_PER_BLOCK = 25          # candidates kept per problem block per channel
MAX_PREDICTIONS = 6          # hard cap on codes returned for one visit
SPLIT_SEED = 20261205

for _d in (DATA_RAW, ARTIFACTS, REPORTS):
    _d.mkdir(parents=True, exist_ok=True)
