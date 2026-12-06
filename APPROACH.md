# Approach

**In:** a Hebrew visit note plus the patient's sex, age and the physician's specialty.
**Out:** one `{code, score, evidence}` per diagnosis the note documents.

```
note ──> segment()      template openers -> blocks, one per documented problem
          per block ──> A  terminology retrieval over Hebrew-translated FY2027 ICD-10-CM
                    └─> B  case-based kNN over previously coded problem blocks
         ──> noisy-OR fuse -> sex/age gate -> threshold -> Platt calibration
```

## 1. What the data forced

Four findings, each of which removed an option.

**498 distinct codes across 510 annotated visits** — about one example per label.
Classification is out: [PLM-ICD][plm-icd]-style supervision needs tens of thousands of
notes. The task is **lookup** in a 98,479-entry catalogue — which also yields the evidence
span for free, because retrieving per problem tells you which text produced each code.

**Many codes are inferences, not words in the note.** `צריבה ותכיפות במתן שתן` ("burning and
frequency on urination") → `N39.0` *Urinary tract infection* shares **no word** with the
description; nor does `טסטוסטרון בוקר נמוך` → `E29.1`. Terminology matching has a hard
ceiling in *any* language, so something else has to supply the symptom→diagnosis step.

*Those two findings are why there are exactly two retrieval channels, and why neither alone
is enough.*

**Problem phrase and code form a 1:1 bank** — 498 phrases, 498 codes, and a phrase
determines its code exactly. Anything that memorises phrases will look excellent for the
wrong reason, so every result below separates seen from unseen phrasing.

**The rank-1 code is identical across all three physicians in 510/510 visits.** They differ
only on *how many* secondary problems to code (506/510 disagreement patterns are subset
chains) — never on specificity or laterality. Pairwise F1 0.956. So the target is the
leave-one-annotator-out ceiling of **0.938**, not 1.0, and primary top-1 is the meaningful
clinical metric.

## 2. Segment the note into problems

A note documents 1–3 problems and receives 1–3 codes, so the whole note is the wrong unit:
one query returns one answer, and nothing tells you which line justifies which code.

Openers were mined by frequency from all 600 notes (`scripts/mine_openers.py`, label-free —
no leakage), covering 99.9% of content lines, then assigned a role by reading the Hebrew
(`nlp/openers.json`): **11 problem** openers start a block, **10 finding** openers attach to
it, **13 boilerplate** prefixes are dropped. `V0003` becomes:

| block | complaint (`סיבת הפנייה:` / `נושא נוסף…`) | supporting finding (`בבדיקה:` / `הממצא…`) | gold |
|---|---|---|---|
| 0 | תסמיני פסיכוזה לצד פרקים אפקטיביים משמעותיים | נדרשת תוכנית טיפול פסיכיאטרית רציפה | `F25.9` |
| 1 | ירידה בחשק המיני ועייפות לאורך זמן | טסטוסטרון בוקר נמוך בשתי מדידות | `E29.1` |

**Validated, not assumed:** 950 problem openers across 600 notes against 793 union codes —
one per diagnosis; block count equals annotated code count on **509/510** visits; and block
*i* ↔ rank-*(i+1)* code holds at **450/450** label purity for phrases seen 3+ times, against
**9.4%** for a within-visit shuffled control.

Rule-based on purpose: it produces every evidence span, so it must be inspectable, and with
one example per label there is nothing to train. An unrecognised opener becomes a *problem*
line rather than being discarded, so an off-template note over-segments instead of silently
losing text.

## 3. Channel A — look it up in ICD-10-CM itself

**Build time** (network, once; nothing below runs at request time):

1. Download `icd10cm-table-and-index-2027.zip` from the CDC FTP — **FY2027, effective
   2026-10-01**, matching the data's `visit_date` range (Oct 2026 – Sep 2027). Codes are not
   stable across releases, so `/version` reports it.
2. Parse the **Tabular List** → **98,479 codes (74,955 billable, 23,524 category-level)**.
   Codes like `S53.401A` never appear literally: the 7th character comes from a separate
   `<sevenChrDef>` and the stem is X-padded to six first. My first version lacked the guard
   for codes needing *no* 7th character and silently dropped ~23,000, `N39.0` included — now
   regression-tested. Category-level parents stay indexed (merely penalised) because six
   annotated codes (`G35`, `I31.3`, `I42.0`, `I47.1`, `M72.2`, `R76.8`) are exactly that.
3. Parse the **Alphabetic Index** for clinical synonyms — 38,689 across 15,369 codes.
4. Translate all **96,798** English strings to Hebrew with `Helsinki-NLP/opus-mt-en-he`
   (78M params, ~25 min CPU).
5. Build the BM25 and character n-gram indexes over the **Hebrew** side.

**Why translate the catalogue, not the note** — the one genuine design decision, following
[Galperin et al. (Findings of ACL 2022)][galperin], the closest prior work there is
(cross-lingual medical linking with Hebrew as the test language, +8.9 F1 over [MDTEL][mdtel]):

- ICD descriptions are clean noun phrases that machine-translate acceptably; Hebrew clinical
  shorthand (`דפקים פריפריים מוחלשים`) does not, and has no sentence context to help.
  [BioELX][bioelx] quantifies the same asymmetry: translated mentions average R@1 **38.0** on
  XL-BEL against **47.8** for direct cross-lingual linking, varying sharply by language.
- Character n-gram matching is worthless across scripts, and it is half of [xMEN][xmen]'s
  winning ensemble. Translating the terminology is what makes it available at all.
- Offline errors are **inspectable and repairable** — I read and repaired some. 96,798
  strings can be audited; ten million incoming notes cannot. It also keeps the translator
  out of the serving image, which is what makes the runtime torch-free and truly offline.

**What translation costs.** Errors are permanent once baked in: Marian hallucinates Latin
tails on short inputs (`Dysuria` → `דיסוריהworld. kgm`, cleaned by dropping Latin runs absent
from the source so EMG/HIV survive) and occasionally produces nonsense (`Impacted cerumen`
→ `ראשי עיר מושפעים`). The subtler failure mattered more: NMT gives exactly **one** rendering
per string and is inconsistent about translating vs transliterating, while clinical Hebrew
uses both — `Sepsis` became `ספיסיס` where notes say `אלח דם`; `contact dermatitis` became
`דלקת עור` where notes say `דרמטיטיס`. The Alphabetic Index is the fix: several English
synonyms per code give several Hebrew surface forms, so either convention lands (`A41.9`
gains *Septicemia*; `D64.9` gains *hemoglobin Low* = `המוגלובין נמוך`). Dev terminology-only
block top-1 rose 0.067 → 0.087. This is Galperin et al.'s "extend the dictionary" step.

**Query time**, mirroring [xMEN][xmen]'s candidate generation plus reranking:

1. **BM25** over Hebrew word tokens → shortlist 400 of 98,479. The weights depend only on
   term frequency and document length, so the whole weighted matrix is precomputed and a
   query reduces to summing a few sparse columns.
2. **Character 3–5-gram cosine** over those 400 → rerank. Characters not words, because
   Hebrew glues the article and prepositions on (`במתן` vs `מתן`); the word tokenizer also
   emits stripped stems for the same reason.

Scored **per line, best line wins** — concatenation dilutes the query
(`בירור סיבת האנמיה טרם הושלם` retrieves `D64.9` alone but is drowned out when joined to a
sentence about pallor). The winning line becomes the evidence span. Then three multipliers:
laterality mismatch ×0.45 (side is encoded in the code; `N63.11` vs `N63.21` differ by one
digit), negated line ×0.7 (damped, not dropped), non-billable parent ×0.88. Laterality
returns a neutral 1.0 whenever *either* side is unstated, so unspecified codes are never
punished for being unspecified.

On `V0003` it returns `F53.1` 0.375 / `F29` 0.334 for block 0 (close, wrong) and `R53` 0.501
"malaise and fatigue" for block 1 — it matched the word "fatigue" and missed the point. That
is its character: it finds what *shares words*. Weak alone (**0.094 micro-F1**), but the only
component that can reach a code nobody has coded before — just over half of test blocks.

## 4. Channel B — look it up in previously coded visits

This supplies the inference step, and it is the realistic production story: a health system
has millions of coded encounters, each one a physician's symptom→diagnosis judgement already
recorded.

Fit on train only (train+dev for the shipped model): segment every annotated visit, align
block *i* to the rank-*(i+1)* code, store `(block text, code, annotator agreement)` →
**632 blocks from 408 visits, 430 distinct codes**. Where no annotator's list length matches
the block count the visit is **skipped, not guessed at** (2 of 510) — a wrong label in the
memory would be retrieved forever.

Query time: character n-gram TF-IDF nearest neighbour, scored
`similarity × (0.7 + 0.3 × agreement)`, where agreement ∈ {0.33, 0.67, 1.0} is the fraction
of physicians who recorded that code. A unanimous precedent outranks a lone one, but can
never shift a score by more than 30%.

On `V0003` it returns `F25.9` 1.000 and `E29.1` 1.000 — both exact phrase matches, and both
correct. `V0003` is a dev visit, so it has *seen* that note. On unseen phrasing it is nearly
blind: **top-1 = 0.167**. Memorising phrases scores brilliantly here for a reason that will
not transfer, which is why the evaluation stratifies.

## 5. Fuse, then four steps before output

**Noisy-OR, not a weighted average:**
`score = 1 − Π(1 − wᵢ·scoreᵢ)`, with `w_terminology = 0.65`, `w_casebased = 1.0`.
Either channel alone can justify a code, so one strong vote must not be halved by the
other's silence — the channels have disjoint competencies, so silence is not disagreement —
and a code both like should outrank a code only one likes. Stays in [0,1] without
renormalising. `V0003` block 0: `1 − (1 − 0.65×0.316)(1 − 1.0) = 1.000` for `F25.9`, against
0.274 for `Z71.42` on terminology evidence alone.

**Plausibility gate.** Codes the patient cannot have are dropped *before* ranking, so an
impossible code is never a block winner. On `V0003` this discarded `E29.1` — *testicular*
hypofunction for a 67-year-old woman — despite its 1.000 score. All three physicians
annotated it anyway, so the gate costs me a point here and I would keep it: it also stopped
`N41.0` prostatitis on a 34-year-old woman, which is why it exists. CMS ships the real
sex/age edits in the Medicare Code Editor rather than the XML, so this is a small, auditable
keyword and code-range rule.

**Thresholds.** A block's winner must clear 0.50; an *extra* code for the same block must
clear 0.55, since a second code for one problem is a stronger claim. Both tuned on dev. If
nothing clears, the single best guess is returned and the low score says so.

**Evidence selection.** If the terminology channel backed the code, its own matched line is
the evidence — it scored line by line, so it knows. If only the case-based channel did, it
matched a whole block and cannot discriminate between lines, so the complaint line is used.
Token overlap had otherwise picked the referral line over the breast-lump complaint on
`V0001`.

**Calibration.** The fused score is a similarity and the contract promises a confidence, so
a logistic (Platt, `C=100` by 5-fold dev CV) maps it to the observed probability of being in
the reference set — then it is *measured*: Brier 0.059, ECE 0.063. Isotonic was tried first
and collapsed a visit's predictions onto 4 distinct values — well calibrated, useless for
ranking — against Platt's 65. Fused 1.000 is reported as 0.964.

```json
{"visit_id": "V0003", "n_problem_blocks": 2,
 "predictions": [{"code": "F25.9", "score": 0.964,
                  "evidence": "תסמיני פסיכוזה לצד פרקים אפקטיביים משמעותיים"}]}
```

## 6. Results, and where they come from

Full tables and methodology are in [EVALUATION.md](EVALUATION.md): a frozen 60/20/20 split
by visit, everything fitted on train+dev, **test scored once**, and all three reference
definitions (union / majority / strict) reported side by side — with no gold label, a single
number would be a choice disguised as a fact.

**Test, majority reference: micro F1 0.561, primary top-1 0.480, against a human ceiling of
0.938.** Block top-1 is **1.000** on phrasing seen in training and **0.240** on unseen.

| component | contributes | measured |
|---|---|---|
| Segmentation | the decomposition and every evidence span | 509/510 block counts |
| Case-based | essentially all of the score | 1.000 seen / 0.167 unseen |
| Terminology | little score, but *independently* | 0.094 alone; lifts unseen 0.167 → 0.240 |
| Fusion + rules | primary top-1, exact set, calibration | macro F1 up, micro F1 slightly down |

Fusion is not a free win: against case-based alone it improves macro F1 (0.471 → 0.505),
primary top-1 (0.441 → 0.480) and exact set (0.324 → 0.343), but micro F1 drops
(0.578 → 0.561) because the terminology channel also adds false positives.

Three real test failures explain the score better than the score does:

| visit | gold → predicted | what happened |
|---|---|---|
| `V0015` | `F80.9` → *suppressed* | Terminology ranked `F80.9` first in its block at 0.536 → fused 0.348, below the 0.50 threshold. Case-based had never seen the phrase. Right answer, discarded by a correctly-tuned threshold — dev taught it to distrust terminology-only evidence, which is wrong 90% of the time. |
| `V0033` | `N30.00` → `N10` | Case-based retrieved pyelonephritis from a *different* stored phrase about fever and flank pain, while the note's finding line says `ללא סימני פיאלונפריטיס` — "no signs of pyelonephritis". The negation penalty applies only in the terminology channel. A known, fixable gap. |
| `V0035` | `F32.1` → `F33.1` | *Single* episode coded as *recurrent*. The note says `אפיזודה דיכאונית מג'ורית יחידה`; the nearest stored block said "recurrent episodes". One word apart, one code apart. |

**The uncomfortable summary:** most of the headline number is the case-based channel
recognising phrases it has seen. The terminology channel is the part that would still work on
a note from a real clinic, and it is weak. That is why the unseen-phrase figure (0.240) is
the number I would quote to anyone deciding whether to deploy this.

## 7. Alternatives considered and rejected

**Translate the note at query time** — rejected in §3: translation-direction quality, the
auditability asymmetry, and a seq2seq model plus PyTorch on the request path of an otherwise
torch-free 642MB image.

**Train a classifier on the codebook.** It would contain no more information than the
codebook: with one description per class, each learned weight vector converges to an
encoding of its own description — a bi-encoder retriever with extra steps, plus a 98k-class
output layer and a retrain every release. And the missing knowledge is not on the page:
nothing in the Tabular List says burning plus frequency implies `N39.0`. The strongest form
of the idea — training over the hierarchy so codes borrow strength from relatives
([Song et al. 2019][song]) — lifts zero-shot F1 from ≈0 to 0.209, the same band this system's
unseen stratum already reaches. A classifier is unambiguously right with a *different
corpus*: millions of coded encounters, which is what [PLM-ICD][plm-icd]'s 0.58–0.60 micro-F1
rests on. Blocked here by 510 notes and 498 labels, not by classification being wrong.

**Dense multilingual embeddings ([SapBERT-XLM-R][sapbert]).** ~2GB and PyTorch back in the
runtime, and the error taxonomy says the failures are not the paraphrase slips a better
encoder fixes — 45.5% of blocks miss the category entirely against 1.2% near-misses. Still
the first thing I would try next.

**Back-translation for extra Hebrew phrasings — built and measured, then rejected.** It
targets a real failure (one rendering per string). I round-tripped the whole terminology
(`EN → HE → EN' → HE'` via `opus-mt-sem-en` and `opus-mt-en-he`, both [OPUS-MT][opusmt]),
producing 85,287 second renderings, and indexed them two ways:

| arm | best cosine weight | dev block top-1 |
|---|---|---|
| shipped index | 0.65 | **0.0872** |
| + round trip, all surface forms | 0.80 | 0.0805 |
| + round trip, description only | 0.65 | 0.0671 |

Neither beat the baseline. The *smaller* addition did worse, which rules out document
dilution: the added text is wrong, not merely diluting. Round-tripping two mediocre models
compounds their errors instead of sampling paraphrases — `זיהום בדרכי השתן` returned as
`זיהום קוסינוס`, and the `ספיסיס` I hoped would become `אלח דם` became `ספייס`. One block out
of 149 separates the better arm from the baseline, so the fair verdict is that it did not
help rather than that it hurts; either way it cost a second NMT model and a 48% larger index
for nothing.

## 8. Assumptions and limitations

- The notes are synthetic and templated. 99.9% opener coverage will not survive real Hebrew
  clinical prose, and the opener list is the first thing that breaks — everything downstream
  depends on it.
- Because phrase determines code exactly, **the absolute numbers overstate real-world
  performance**; the unseen-phrase stratum (0.240 top-1) is the closer estimate.
- Failures are not near-misses: of 156 test blocks, 53.2% correct, 45.5% wrong category,
  1.2% same-category or over-general. Nothing for a hierarchy-aware metric to rescue — which
  also implies a better encoder is not the obvious fix.
- NMT errors in the Hebrew terminology are permanent and only spot-checked, never audited at
  scale.
- `M13.9` does not exist in FY2027 (*Polyarthritis, unspecified* is now `M13.0`) despite
  being one of the most-used annotated codes, so one code in 498 is unreachable by
  construction. The annotations were evidently made against an earlier release.
- Negation is a cue list, not a scope parser, and applies only in the terminology channel —
  which is how `V0033` happened.
- Sex and age are a coarse gate, not the real CMS edits. No `excludes1`/`excludes2` or
  code-first enforcement, so the system can propose pairs a real coder would reject.
- `physician_specialty`, `encounter_type`, `visit_type` and `care_setting` are accepted by
  the API and ignored; a specialty-to-chapter prior was planned and not built.
- Returning a best guess rather than nothing when everything is below threshold — a visibly
  wrong code at 0.07 on the assignment's own urinary example — is a product decision I would
  want to make with a clinician.
- Scores are calibrated on 102 dev visits of synthetic text; real notes would need
  recalibrating before anyone trusted a threshold.
- Single-visit scope, no patient history — though each patient appears exactly once here.

## 9. Related work

**Shaped the design.**

- **[Galperin, Schnapp & Elhadad (2022)][galperin]** — *Cross-Lingual UMLS NEL using UMLS
  Dictionary Fine-Tuning*, Findings of ACL 2022. The closest prior work that exists:
  cross-lingual medical linking with **Hebrew as the test language**, +8.9 F1 over
  [MDTEL][mdtel]. Source of translating the terminology offline
  (`icd/translate_terms.py`) and of extending the dictionary with synonyms
  (`icd/alphaindex.py`).
- **[Borchert, Llorca, Roller, Arnrich & Schapranow (2024)][xmen]** — *xMEN*, JAMIA Open
  8(1):ooae147. The retrieval shape: lexical candidate generation then reranking
  (`retrieve/terminology.py`). Only the lexical half is built here, and it is available at
  all because translation puts the terminology in the query's script.

**Used to rule options out.**

- **[BioELX (2026)][bioelx]**, Findings of EMNLP 2026 — translated mentions reach R@1 38.0
  against 47.8 for direct cross-lingual linking. The case against query-time translation.
- **[Huang, Tsai & Chen (2022)][plm-icd]** — *PLM-ICD*, ClinicalNLP @ NAACL 2022. Micro-F1
  0.58–0.60 on MIMIC-III full: right with a real corpus, unreachable with 498 labels.
- **[Song, Zhang, Sadoughi, Xie & Xing (2019)][song]** — *Generalized Zero-shot ICD Coding*
  (IJCAI 2020). The published ceiling for training on the codebook plus hierarchy:
  zero-shot F1 ≈0 → 0.209.
- **[Liu, Vulić, Korhonen & Collier (2021)][sapbert]**, ACL 2021 — SapBERT-XLM-R, the dense
  channel not built, and the next thing to try.

Tools: [OPUS-MT / MarianMT][opusmt] for translation; BM25 as formulated by Robertson &
Zaragoza (2009); Platt (1999) scaling for calibration.

[galperin]: https://aclanthology.org/2022.findings-acl.266/
[xmen]: https://pmc.ncbi.nlm.nih.gov/articles/PMC11671143/
[bioelx]: https://aclanthology.org/2026.findings-emnlp.1109/
[plm-icd]: https://aclanthology.org/2022.clinicalnlp-1.2/
[song]: https://arxiv.org/abs/1909.13154
[sapbert]: https://arxiv.org/abs/2105.14398
[mdtel]: https://academic.oup.com/jamia/article/27/10/1585/5903800
[opusmt]: https://aclanthology.org/2020.eamt-1.61/
