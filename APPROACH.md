# Approach

Hebrew visit note in; `{code, score, evidence}` per documented diagnosis out.

```
note → segment()             template openers → one block per problem
  per block → A terminology  BM25 + char n-gram over Hebrew-translated FY2027 ICD-10-CM
            → B case-based   char n-gram kNN over previously coded blocks
          → noisy-OR → sex/age gate → thresholds → Platt calibration
```

## Data facts that set the design

- **498 distinct codes / 510 annotated visits** (~1 example per label). Classification is
  out; this is retrieval against the terminology. Retrieving per problem also produces the
  evidence span.
- **Many codes are inferences.** `צריבה ותכיפות במתן שתן` → `N39.0` *Urinary tract
  infection* shares no word with the description. No terminology matcher closes that gap in
  any language — hence a second channel.
- **Phrase ↔ code is 1:1** (498 phrases, 498 codes). Memorisation scores well for the wrong
  reason, so every result splits seen vs unseen phrasing.
- **Rank-1 code unanimous across all three physicians in 510/510 visits**; disagreement is
  only about how many secondary codes (506/510 patterns are subset chains), never
  specificity or laterality. Pairwise F1 0.956 → the ceiling is 0.938, not 1.0.

## Segmentation (`nlp/segment.py`)

Notes are template-generated. Openers mined by frequency from all 600 notes
(`scripts/mine_openers.py`, label-free), 99.9% line coverage, roles assigned by reading the
Hebrew: 11 problem openers start a block, 10 finding openers attach to it, 13 boilerplate
prefixes are dropped.

Checks: 950 problem openers against 793 union codes; block count equals annotated code count
on 509/510 visits; block *i* ↔ rank-*(i+1)* code gives 450/450 phrase→code purity against
9.4% for a shuffled control.

Rule-based because it produces every evidence span and has to be inspectable. An unknown
opener is treated as a problem line, so off-template notes over-segment rather than lose
text.

## Channel A — terminology (`retrieve/terminology.py`)

Build, with network, once:

1. CDC `icd10cm-table-and-index-2027.zip` — **FY2027, effective 2026-10-01**, matching the
   data's Oct 2026 – Sep 2027 visit dates. Reported by `/version`.
2. Tabular List → **98,479 codes (74,955 billable)**. 7th characters live in a separate
   `<sevenChrDef>` and need X-padding; a missing guard once dropped ~23,000 codes including
   `N39.0`, now regression-tested. Category-level parents stay indexed but penalised — six
   annotated codes are parents.
3. Alphabetic Index → 38,689 synonyms over 15,369 codes.
4. 96,798 English strings → Hebrew via `opus-mt-en-he` (78M params, ~25 min CPU).
5. BM25 and char-n-gram indexes over the Hebrew side.

Why translate the catalogue and not the note, following [Galperin et al.][galperin] (Hebrew
test language, +8.9 F1 over [MDTEL][mdtel]):

- ICD descriptions are clean noun phrases and translate acceptably; Hebrew clinical shorthand
  (`דפקים פריפריים מוחלשים`) does not. [BioELX][bioelx]: translated mentions reach R@1 38.0
  against 47.8 for direct cross-lingual linking.
- Char n-grams are useless across scripts, and they are half of [xMEN][xmen]'s ensemble.
- Build-time errors are inspectable and repairable; per-request ones are not. It also keeps
  torch out of the runtime.

Translation is the main weakness. Marian hallucinates on short inputs (`Dysuria` →
`דיסוריהworld. kgm`; Latin runs absent from the source are stripped, EMG/HIV kept) and gives
one rendering per string, inconsistently translating vs transliterating — `Sepsis` →
`ספיסיס` where the notes say `אלח דם`. The Alphabetic Index is the fix: several English
synonyms per code give several Hebrew forms, so either convention matches. Dev
terminology-only top-1 0.067 → 0.087.

Query: BM25 → 400-candidate shortlist (weights are query-independent, so the matrix is
precomputed and a query is a sparse column sum), then char 3–5-gram cosine rerank —
characters not words, because Hebrew glues on articles and prepositions (`במתן` vs `מתן`).
Scored per line, best line wins; concatenation dilutes (`בירור סיבת האנמיה` retrieves `D64.9`
alone but not when joined to a sentence about pallor). The winning line becomes the evidence
span. Multipliers: laterality mismatch ×0.45, negated line ×0.7, non-billable ×0.88;
laterality stays neutral when either side is unstated.

0.094 micro-F1 alone. Weak, but the only channel that can reach a code never coded before —
half the test blocks.

## Channel B — case-based (`retrieve/casebased.py`)

Historical coded blocks already carry the symptom→diagnosis inference, which is also the
production story. Fit on train (train+dev for the shipped model): 632 blocks from 408 visits,
430 distinct codes. Visits whose block count matches no annotator's list length are skipped
rather than guessed (2 of 510).

char n-gram TF-IDF kNN, `score = similarity × (0.7 + 0.3 × agreement)`, where agreement ∈
{0.33, 0.67, 1.0} is the fraction of physicians who recorded that code.

Exact on phrasing it has seen, near-blind otherwise: top-1 **0.167** unseen.

## Fusion and post-processing

`score = 1 − Π(1 − wᵢ·scoreᵢ)`, with `w_terminology = 0.65`, `w_casebased = 1.0`. Noisy-OR
rather than an average: the channels have disjoint competencies, so one channel's silence is
not disagreement, and agreement between them should compound. Stays in [0,1].

- **Sex/age gate** (`nlp/plausibility.py`), applied before ranking so an impossible code is
  never a block winner. Added after `N41.0` prostatitis came back for a 34-year-old woman. It
  also drops `E29.1` (testicular hypofunction) for a 67-year-old woman that all three
  physicians annotated — a scoreboard loss I would keep. CMS ships the real sex/age edits in
  the Medicare Code Editor, not the XML, so this is a small keyword and code-range rule.
- **Thresholds**: 0.50 for a block winner, 0.55 for an extra code on the same block, tuned on
  dev. If nothing clears, return the best guess and let the low score say so.
- **Evidence**: the terminology channel's matched line when it backed the code, else the
  complaint line — the case-based channel matches whole blocks and cannot pick a line.
- **Calibration**: Platt, `C=100` by 5-fold dev CV → Brier 0.059, ECE 0.063. Isotonic
  collapsed each visit's scores onto 4 distinct values (calibrated but unrankable) against
  Platt's 65.

## Results

Test, majority reference: **micro F1 0.561, primary top-1 0.480**, against a human ceiling of
**0.938**. Block top-1 **1.000 seen / 0.240 unseen**. Full tables, the three reference
definitions and the frozen 60/20/20 split are in [EVALUATION.md](EVALUATION.md); test was
scored once.

| variant | micro F1 | macro F1 | primary top-1 | exact set |
|---|---|---|---|---|
| terminology only | 0.094 | 0.096 | 0.108 | 0.069 |
| case-based only | 0.578 | 0.471 | 0.441 | 0.324 |
| fused | 0.561 | 0.505 | 0.480 | 0.343 |

Fusion trades micro F1 for macro F1, primary top-1 and exact set: the terminology channel
adds coverage and false positives together. It lifts the unseen stratum 0.167 → 0.240.

Most of the headline is the case-based channel recognising phrases it has seen. 0.240 unseen
is the number that matters for deployment.

| visit | gold → predicted | cause |
|---|---|---|
| V0015 | `F80.9` → suppressed | terminology ranked it first at 0.536 → fused 0.348, under the 0.50 threshold |
| V0033 | `N30.00` → `N10` | neighbour from a different phrase; `ללא סימני פיאלונפריטיס` negation is not applied in channel B |
| V0035 | `F32.1` → `F33.1` | single vs recurrent episode; the nearest stored block said "recurrent" |

## Rejected

- **Note → English at query time.** Translation direction, unauditable per-request errors,
  and a seq2seq model plus torch on the request path of an otherwise torch-free 642MB image.
- **Classifier over the codebook.** With one description per class the weights only encode
  those descriptions — a bi-encoder with extra steps, plus a 98k-way output layer and a
  retrain per release. The missing knowledge is not in the codebook. The best published
  version ([Song et al.][song], descriptions + hierarchy) reaches 0.209 zero-shot F1, the band
  this system's unseen stratum already occupies. The real answer needs a different corpus:
  millions of coded encounters ([PLM-ICD][plm-icd], 0.58–0.60 on MIMIC-III).
- **Dense multilingual encoder ([SapBERT-XLM-R][sapbert]).** ~2GB and torch back in the
  runtime, while 45.5% of errors are wrong-category rather than paraphrase misses. Next thing
  to try.
- **Back-translation for extra Hebrew phrasings — built and measured.** Round-tripped the
  terminology (`EN→HE→EN'→HE'`, 85,287 variants). Dev terminology-only top-1: baseline
  **0.0872**, all surface forms 0.0805, description only 0.0671. Not adopted. The smaller
  addition scored worse, so dilution is not the cause — the round trip compounds NMT error
  (`זיהום בדרכי השתן` → `זיהום קוסינוס`).

## Limitations

- Synthetic, templated notes. The opener list is the first thing to break on real prose, and
  everything downstream depends on it.
- Phrase determines code, so the absolute numbers overstate real performance. The unseen
  stratum (0.240) is the honest estimate.
- 45.5% of test blocks are wrong-category, 1.2% near-misses. No hierarchy-aware metric
  rescues that, and probably no better encoder either.
- NMT errors in the index are permanent and only spot-checked.
- `M13.9` is not in FY2027 (*Polyarthritis, unspecified* is now `M13.0`), so one annotated
  code in 498 is unreachable; the annotations predate the release.
- Negation is a cue list and applies only in channel A. The sex/age gate is coarse, not the
  CMS edits. No `excludes1`/`excludes2` or code-first enforcement, so the system can propose
  pairs a coder would reject.
- `physician_specialty`, `encounter_type`, `visit_type` and `care_setting` are accepted and
  ignored; the specialty→chapter prior was planned, not built.
- Returning a best guess instead of nothing below threshold (a wrong code at 0.07 on the
  assignment's urinary example) is a product call I would want a clinician on.
- Calibrated on 102 synthetic dev visits; needs refitting on real notes.
- Single visit, no patient history.

## References

Shaped the design:

- [Galperin, Schnapp & Elhadad (2022)][galperin], *Cross-Lingual UMLS NEL using UMLS
  Dictionary Fine-Tuning*, Findings of ACL 2022 — closest prior work, Hebrew as the test
  language. Source of translating the terminology offline (`icd/translate_terms.py`) and of
  extending the dictionary with synonyms (`icd/alphaindex.py`).
- [Borchert et al. (2024)][xmen], *xMEN*, JAMIA Open 8(1):ooae147 — lexical candidate
  generation then reranking (`retrieve/terminology.py`); only the lexical half is built here.

Used to rule options out:

- [BioELX (2026)][bioelx], Findings of EMNLP 2026 — translated mentions R@1 38.0 vs 47.8
  direct. Against query-time translation.
- [Huang, Tsai & Chen (2022)][plm-icd], *PLM-ICD*, ClinicalNLP @ NAACL 2022 — 0.58–0.60
  micro-F1 on MIMIC-III full; needs a real corpus.
- [Song et al. (2019)][song], *Generalized Zero-shot ICD Coding* (IJCAI 2020) — 0.209
  zero-shot F1, the ceiling for training on the codebook.
- [Liu et al. (2021)][sapbert], ACL 2021 — SapBERT-XLM-R.

Tools: [OPUS-MT / MarianMT][opusmt]; BM25 per Robertson & Zaragoza (2009); Platt (1999)
scaling.

[galperin]: https://aclanthology.org/2022.findings-acl.266/
[xmen]: https://pmc.ncbi.nlm.nih.gov/articles/PMC11671143/
[bioelx]: https://aclanthology.org/2026.findings-emnlp.1109/
[plm-icd]: https://aclanthology.org/2022.clinicalnlp-1.2/
[song]: https://arxiv.org/abs/1909.13154
[sapbert]: https://arxiv.org/abs/2105.14398
[mdtel]: https://academic.oup.com/jamia/article/27/10/1585/5903800
[opusmt]: https://aclanthology.org/2020.eamt-1.61/
