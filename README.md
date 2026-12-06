# ClinicalNote2Diagnoses

Suggests ICD-10-CM diagnosis codes for a Hebrew clinical visit note, returning for each
suggestion a **code**, a **score** and the **supporting evidence span** from the note.

```json
{
  "visit_id": "V0001",
  "n_problem_blocks": 1,
  "predictions": [
    {
      "code": "N63.11",
      "score": 0.964,
      "evidence": "גוש חדש ברביע העליון-חיצוני של שד ימין"
    }
  ]
}
```

## Run it

Requires Docker with a working Linux container backend — on Windows that means WSL2
must be installed (`wsl --install`, then reboot); Docker Desktop will build images
without it but cannot start containers. The **build** needs network access (it
downloads the ICD-10-CM release from the CDC); the **running service does not**.

```bash
docker compose up --build
```

The build takes about two minutes and produces a **642 MB** image. It carries no
PyTorch and no translation model: those are build-stage only, and the multi-stage
Dockerfile drops them.

The API is then on <http://localhost:8000>, with interactive docs at
<http://localhost:8000/docs>.

```bash
# health and provenance
curl localhost:8000/health
curl localhost:8000/version

# one visit -- ready-made request bodies live in examples/
curl -X POST localhost:8000/predict \
  -H 'Content-Type: application/json' --data-binary @examples/visit.json

#   examples/visit.json        one problem   -> N63.11
#   examples/visit_multi.json  two problems  -> G60.9 + M47.812 (+ a third, lower)
#   examples/visit_uti.json    a case it gets WRONG, at a correctly low score

# add ?detail=true to see which channel produced each code and which
# terminology term or past case it matched
curl -X POST 'localhost:8000/predict?detail=true' -H 'Content-Type: application/json' -d '{...}'
```

### On Windows: reading the Hebrew

The API always returns correct UTF-8, but PowerShell mangles it — `Invoke-RestMethod`
decodes responses as Latin-1, and piping one native command into another re-encodes to
`$OutputEncoding` (ASCII by default) and adds a BOM. Either use the browser, or let
Python make the request so no shell touches the bytes:

```powershell
python scripts/predict.py examples/visit.json
python scripts/predict.py examples/visit_multi.json --detail
python scripts/predict.py --note "סיבת הפנייה: כאב בכתף ימין." --sex M --age 55
```

Git Bash, WSL, macOS and Linux shells are unaffected.

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | liveness plus index sizes |
| `GET` | `/version` | ICD-10-CM release, source URL, fusion parameters |
| `POST` | `/predict` | one visit; `?detail=true` adds provenance |
| `POST` | `/predict/batch` | many visits in one call |
| `POST` | `/segment` | the problem-block segmentation on its own |

### Proving it runs offline

```bash
docker compose up --build -d
docker run --rm --network none -p 8001:8000 clinicalnote2diagnoses:0.1.0 &
curl -X POST localhost:8001/predict -H 'Content-Type: application/json' \
  -d '{"note_text":"סיבת הפנייה: כאב בכתף ימין.\nבבדיקה: הגבלה בהרמת היד."}'
```

## Run it without Docker

```bash
python -m venv .venv && . .venv/Scripts/activate   # or bin/activate
pip install -r requirements.txt && pip install -e .

python scripts/build_artifacts.py                  # downloads the release, builds indices
uvicorn c2d.api:app --port 8000
```

Batch inference over a CSV:

```bash
python -m c2d.cli --input Task/visits.csv --out predictions.jsonl
python -m c2d.cli --unannotated-only --out reports/predictions_unannotated.jsonl
```

## Reproduce the evaluation

```bash
pip install -r requirements-dev.txt
python -m c2d.evaluation.run_eval     # writes reports/evaluation.json
pytest                                 # 42 tests
```

Results and their interpretation are in [EVALUATION.md](EVALUATION.md). The approach and
the reasoning behind it are in [APPROACH.md](APPROACH.md), whose last section credits the
prior work the design draws on — chiefly Galperin et al. (Findings of ACL 2022) for
translating the terminology rather than the note, and xMEN for the two-stage retrieval.

## ICD-10-CM release used

| | |
|---|---|
| Release | **FY2027**, effective **2026-10-01** |
| File | `icd10cm-table-and-index-2027.zip` → `icd10cm-tabular_-2027.xml` |
| Source | <https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/ICD10CM/2027/> |
| Parsed | 98,479 codes — 74,955 billable leaves + 23,524 category-level |

FY2027 is the release in force for the dataset's visit dates (October 2026 – September
2027). It is downloaded during the Docker build and pinned in `src/c2d/config.py`.

## How it works

```
note_text
  │
  ├─ segment()            split into problem blocks using template openers mined from
  │                       the corpus; each block = one documented problem
  │
  ├─ per block, two channels:
  │    terminology        BM25 + character n-gram cosine against the FY2027 terminology,
  │                       translated into Hebrew once at build time
  │    case-based         character n-gram kNN over problem blocks from previously
  │                       coded visits (train+dev only)
  │
  ├─ fuse()               noisy-OR across channels, then Platt score calibration
  └─ assemble()           best code per block, extra codes above a threshold
```

The two channels cover each other's blind spot: terminology retrieval reaches codes the
system has never seen coded but cannot make the symptom-to-diagnosis leap, while the
case-based channel makes that leap but only for phrasings it has encountered. See
[APPROACH.md](APPROACH.md).

## Repository layout

```
src/c2d/
  config.py              paths, the pinned ICD release, tunables
  data.py                visit / annotation loading and the reference-set definitions
  predict.py             the predictor: note in, scored codes with evidence out
  api.py                 FastAPI service
  cli.py                 batch inference
  icd/
    fetch.py             download + unpack the CDC release (build time only)
    tabular.py           parse the Tabular List XML, expand 7th characters
    alphaindex.py        parse the Alphabetic Index XML for extra synonyms
    translate_terms.py   translate the terminology into Hebrew (build time only)
    build_index.py       build the BM25 + character n-gram retrieval index
    index_model.py       the index type and the Hebrew-aware tokenizer
    hierarchy.py         ancestors and partial-credit similarity
  nlp/
    openers.json         the mined template openers and their roles
    segment.py           note -> problem blocks (and the evidence spans)
    laterality.py        left/right agreement between note and code
    plausibility.py      drop codes the patient's sex or age rules out
  retrieve/
    base.py              Candidate type, Hebrew normalisation
    terminology.py       channel 1
    casebased.py         channel 2
    fuse.py              noisy-OR fusion, Platt score calibration
  evaluation/
    splits.py            the frozen 60/20/20 split (splits.json is committed)
    metrics.py           set / ranking / hierarchical / calibration metrics
    human_ceiling.py     leave-one-annotator-out ceiling
    run_eval.py          the full evaluation
    report_md.py         render EVALUATION.md from the report JSON
scripts/
  mine_openers.py        derive the template openers from the notes (label-free)
  build_artifacts.py     build everything the runtime needs
  predict.py             API client that prints Hebrew correctly on Windows
  error_analysis.py      error taxonomy over a split
examples/                ready-made /predict request bodies
Task/                    the provided visits.csv and physician_annotations.csv
tests/                   42 tests
reports/                 evaluation output
```

## What is committed versus built

| | Where it comes from |
|---|---|
| `artifacts/icd_terms_he.json.gz` | **committed** — the Hebrew terminology. Regenerating it needs a translation model and ~20 min, so it ships as a derived cache; rebuild with `python -m c2d.icd.translate_terms`. |
| `artifacts/fusion_params.json`, `calibrator.joblib` | **committed** — chosen on the dev split by `run_eval`. |
| `src/c2d/evaluation/splits.json` | **committed** — so results stay reproducible. |
| `data/raw/*` | downloaded from the CDC during the build. |
| `artifacts/terminology_index.joblib`, `casebased_index.joblib` | built by `scripts/build_artifacts.py`. |

This split is why the runtime image carries no PyTorch and no translation model.
