# Approach

## 0. What the problem is, and the two facts that decided everything

**Input:** one Hebrew visit note plus the patient's sex, age and the physician's specialty.
**Required output:** a list of `{code, score, evidence}`.

Here is a real note, `V0003`, with the role of each line:

```
L0  ביקור מרפאתי. בת 67.                                       ← boilerplate
L1  סיבת הפנייה: תסמיני פסיכוזה לצד פרקים אפקטיביים משמעותיים.    ← "reason for referral:"
L2  בבדיקה: נדרשת תוכנית טיפול פסיכיאטרית רציפה.                 ← "on examination:"
L3  נושא נוסף שהועלה בביקור: ירידה בחשק המיני ועייפות לאורך זמן.   ← "additional issue raised:"
L4  הממצא המחזק את התלונה הנוספת: טסטוסטרון בוקר נמוך בשתי מדידות. ← "the finding supporting it:"
L5  נקבעו בדיקות והנחיות טיפול מותאמות לממצאים...                 ← boilerplate
```

All three physicians annotated `F25.9` (schizoaffective disorder) and then `E29.1`
(testicular hypofunction).

Two properties of this dataset decided the entire design.

**(a) 498 distinct codes across 510 annotated visits.** Roughly one example per label —
there is no second example of anything to learn from. Supervised multi-label
classification over the code space, which is what works on English discharge summaries
([PLM-ICD][plm-icd], BioBERT with label attention), is a non-starter at this scale. The task is
therefore *lookup*: given this text, find the right entry in a 98,479-entry catalogue.
That reframing is also what produces the evidence span the output contract asks for — if
you retrieve per problem, you know which text produced each code.

**(b) Many gold codes are inferences, not words in the note.**
`גוש חדש ברביע העליון-חיצוני של שד ימין` ("new lump in the upper-outer quadrant of the
right breast") → `N63.11` is almost a literal match; you can look that up.
But `צריבה ותכיפות במתן שתן` ("burning and frequency on urination") → `N39.0`
*Urinary tract infection, site not specified* shares **not one word** with the code's
description, and nor does `טסטוסטרון בוקר נמוך` → `E29.1`. No dictionary lookup in any
language finds those. A physician finds them by knowing what the symptoms mean.

Those two facts are why there are exactly two retrieval components, and why neither alone
is enough.

A third fact is what makes the evaluation honest rather than flattering: **problem phrase
and code form a 1:1 bank** — 498 distinct problem phrases, 498 distinct codes, and a
phrase determines its code exactly. Any system that remembers phrases will look excellent
for the wrong reason, which is why every result below separates seen from unseen phrasing.

And one fact about the labels that sets the target: **the rank-1 code is identical across
all three physicians in 510 of 510 visits.** Where they differ — 506 of 510 disagreement
patterns are strict subset chains — it is only about *how many* secondary problems to
code. Not one disagreement is a specificity or laterality dispute. Pairwise agreement is
F1 0.956, Jaccard 0.935. That is the ceiling a system competes against, not 1.0.

## 1. Split the note into problems

A note documents 1–3 separate problems and receives 1–3 codes. Hand the whole note to a
retriever and you get one answer where three are needed, with no way to say which text
supports which code — and the brief requires evidence per code.

So the note is first cut into **blocks**, one per documented problem. The notes are
template-generated, so the cue phrases are a closed set. I mined the line-openers from all
600 notes by frequency (`scripts/mine_openers.py`, label-free, so nothing leaks from the
annotations into the segmenter), which covers 99.9% of content lines, then assigned each
opener a role by reading the Hebrew (`nlp/openers.json`): 11 **problem** openers that start
a new block, 10 **finding** openers that attach to the open block, 13 **boilerplate**
prefixes that are discarded.

`V0003` becomes:

| block | complaint line | supporting finding |
|---|---|---|
| 0 | תסמיני פסיכוזה לצד פרקים אפקטיביים משמעותיים | נדרשת תוכנית טיפול פסיכיאטרית רציפה |
| 1 | ירידה בחשק המיני ועייפות לאורך זמן | טסטוסטרון בוקר נמוך בשתי מדידות |

**Why I trust this.** There are exactly 950 problem openers across the 600 notes against
793 union codes in the 510 annotated visits — one problem opener per diagnosis. Segmenting
on that basis produces a block count equal to the annotated code count on **509 of 510**
visits. And physicians list codes in the order the note documents the problems, so block
*i* takes the rank-*(i+1)* code; I validated that alignment by label purity rather than
assuming it — of problem phrases appearing three or more times, **450/450** map to a single
code under it, against **9.4%** under a within-visit shuffled control.

Segmentation is deliberately rule-based rather than learned. It is what produces every
evidence span, so it has to be inspectable — and with one example per label there is
nothing to train it on anyway. One safeguard: an unrecognised opener is treated as a
*problem* line, not discarded, so a note that breaks the template gets over-segmented
rather than silently losing clinical text.

Each block is now a single question — "what code is this problem?" — and the block's own
lines are its evidence span, for free.

## 2. Channel A — look it up in ICD-10-CM itself

### At build time (needs the network, runs once)

1. Download `icd10cm-table-and-index-2027.zip` from the CDC FTP — **FY2027, effective
   2026-10-01**, chosen because the `visit_date` range in the data is Oct 2026 – Sep 2027,
   exactly the FY2027 window. Codes are not stable across releases, so the release is part
   of the answer and `/version` reports it.
2. Parse the **Tabular List** XML into every code and description. One trap: codes such as
   `S53.401A` never appear literally in the XML — the 7th character comes from a separate
   `<sevenChrDef>` block and the stem is X-padded to six characters first. My first version
   lacked the guard for codes needing *no* 7th character and silently dropped ~23,000 of
   them, including plain leaves like `N39.0`. Fixed, and regression-tested →
   **98,479 codes (74,955 billable, 23,524 category-level)**.
3. Parse the **Alphabetic Index** XML for the terms a clinician actually reaches for, so
   each code has several ways of being said rather than one.
4. Translate all **96,798** English strings into Hebrew with `Helsinki-NLP/opus-mt-en-he`
   (78M parameters, ~25 minutes on CPU).
5. Build the two lexical indexes over the **Hebrew** side and save them.

Only leaves are properly assignable, but category-level codes stay in the index and are
merely penalised, because six of the physicians' own annotated codes (`G35`, `I31.3`,
`I42.0`, `I47.1`, `M72.2`, `R76.8`) are category-level parents that FY2027 subdivided.
Dropping non-leaves for correctness would have made those unreachable.

### Why translate the catalogue instead of the note

This is the one genuine design decision, and it follows [Galperin et al. (Findings of ACL
2022)][galperin] — the closest prior work there is, cross-lingual medical entity linking with Hebrew
as the test language, +8.9 F1 over the previous state of the art. Their recipe: construct a
translated dictionary offline, then match in the target language.

The intuitive alternative — translate the note into English and retrieve in English — is
weaker, for a concrete reason. ICD descriptions are clean noun phrases ("Urinary tract
infection, site not specified") that machine-translate acceptably, while Hebrew clinical
shorthand such as `דפקים פריפריים מוחלשים` translates badly and has no sentence context to
help. Translate the side that translates well. [BioELX][bioelx] reports the same thing from
the other direction and quantifies it: linking *translated* mentions averages R@1 38.0 on
XL-BEL against 47.8 for linking the original multilingual mentions directly, and the
effectiveness of translation varies sharply by language — which is exactly the risk a
low-resource language like Hebrew carries.

There is a second reason that matters as much. Character n-gram matching is worthless
across scripts, and it is half of [xMEN][xmen]'s winning lexical-plus-dense ensemble. Getting the
terminology into Hebrew is what makes that half available at all.

And a third, which is operational rather than linguistic: translating offline means the
errors are **inspectable, cacheable and repairable** — I read them and repaired some.
Translating at query time would convert a fixed, auditable error into a per-request
invisible one. 96,798 strings can be audited; ten million incoming notes cannot. It also
keeps the translator out of the serving image entirely, which is what makes the runtime
torch-free and genuinely offline.

### What translation actually costs

The quality is mixed and the errors are permanent once baked into the index. Marian
hallucinates Latin tails on very short inputs (`Dysuria` → `דיסוריהworld. kgm`, cleaned by
dropping Latin runs absent from the source so acronyms like EMG and HIV survive), drops
modifiers, and occasionally produces nonsense (`Impacted cerumen` → `ראשי עיר מושפעים`,
"affected city heads").

The failure mode that mattered most was subtler. NMT produces exactly one Hebrew rendering
per English string and is inconsistent about translating versus transliterating, while
clinical Hebrew uses both conventions. It rendered `Sepsis` as the transliterated `ספיסיס`
where the notes say the native `אלח דם`, and rendered `contact dermatitis` natively as
`דלקת עור` where the notes say `דרמטיטיס`. Retrieval was excellent when the convention
happened to align (`I47.1` at 0.81, `H61.21` at 0.92) and hopeless when it did not.

The fix was the Alphabetic Index — 38,689 English synonyms across 15,369 codes, each
translated — so most codes carry several Hebrew surface forms and either convention can
land. `A41.9` gains *Septicemia*; `D64.9` gains *hemoglobin Low*, which is literally what
the note says (`המוגלובין נמוך`). Dev terminology-only block top-1 rose from 0.067 to
0.087 and top-5 from 0.168 to 0.188 — a modest gain, but the structurally right move. This
is [Galperin et al.][galperin]'s "extend the dictionary" step.

### At query time

Two stages per block, mirroring [xMEN][xmen]'s lexical candidate generation plus reranking:

1. **BM25** over Hebrew word tokens → shortlist 400 of 98,479. Fast, high recall, poor
   precision. The BM25 weights depend only on term frequency and document length, so the
   whole weighted matrix is precomputed at build time and a query reduces to summing a few
   sparse columns.
2. **Character 3–5-gram cosine** over those 400 → rerank. Character n-grams rather than
   words because Hebrew glues the definite article and prepositions onto the word
   (`במתן` and `מתן` are one word with and without a preposition); character overlap sees
   through that, word matching does not. The word-level tokenizer also emits stripped stems
   alongside the originals for the same reason.

Scoring happens **per line, best line wins** — not on the concatenated block.
Concatenation dilutes the query: `בירור סיבת האנמיה טרם הושלם` retrieves `D64.9` on its own
but is drowned out when joined to a sentence about pallor and fatigue. The line that won is
recorded, and becomes the prediction's evidence span.

Then three adjustments: laterality mismatch ×0.45 (side is encoded in the code itself, and
`N63.11` versus `N63.21` differ by one digit while reading identically to a lexical
matcher), a negated line ×0.7 (damped, not dropped — negated terms still carry topical
signal), and a non-billable parent ×0.88. Laterality returns a neutral 1.0 whenever
*either* side is unstated, so an unspecified-laterality code is never punished for being
unspecified; only a genuine left-versus-right conflict is penalised.

### What this channel does on `V0003`

| block | top terminology candidates | |
|---|---|---|
| 0 | `F53.1` 0.375, `F29` 0.334 — "puerperal psychosis", "psychosis unspecified" | close but wrong |
| 1 | `R53` 0.501 — "malaise and fatigue" | matched the word "fatigue", missed the point |

That is this channel's character: it finds things that *share words* with the note. It is
weak alone — **0.094 micro-F1** — but it is the only part that can reach a code nobody has
ever coded before, which on this data is just over half the test blocks.

## 3. Channel B — look it up in previously coded visits

This is the component that handles fact (b). A health system has millions of coded
encounters, and each one is a physician's symptom-to-diagnosis inference already made and
recorded. That is also why this is the realistic production story, not a shortcut.

Fit on the train split only (train+dev for the shipped model): segment every annotated
visit, align block *i* to the rank-*(i+1)* code, and store `(block text, code, how many of
the three annotators agreed)`. 408 visits → 632 stored blocks covering 430 distinct codes. Where no annotator's list
length matches the block count the visit is **skipped rather than guessed at** — 2 of 510.
Guessing would inject a wrong label into the memory that then gets retrieved forever.

At query time: character n-gram TF-IDF nearest neighbour over the stored blocks, scored

```
score = similarity × (0.7 + 0.3 × agreement)
```

where `agreement` ∈ {0.33, 0.67, 1.0} is the fraction of physicians who recorded that code.
A unanimous precedent outranks one a single annotator wrote down, but the form means
agreement modulates rather than dominates — it can never move a score by more than 30%.

On `V0003`:

| block | case-based | |
|---|---|---|
| 0 | `F25.9` 1.000 | exact phrase match |
| 1 | `E29.1` 1.000 | exact phrase match |

Both correct — and this is exactly where honesty is required. `V0003` is in the dev split,
so this channel has seen that note. On a phrase it has not seen it is nearly blind:
**top-1 = 0.167**. Because the dataset's phrases form a 1:1 bank with the codes, memorising
phrases scores brilliantly for a reason that will not transfer. Hence the seen/unseen
stratification throughout the evaluation.

## 4. Combine them

Per code, a **noisy-OR** rather than a weighted average:

```
score = 1 − Π (1 − wᵢ · scoreᵢ)        w_terminology = 0.65,  w_casebased = 1.0
```

Two properties this gives and an average does not. First, **either channel alone can
justify a code**, so one strong vote should not be halved by the other's silence — the
channels have disjoint competencies, so silence is not disagreement. Second, **a code both
channels like should outrank a code only one likes.** Noisy-OR delivers both and stays
inside [0, 1] without renormalising.

`V0003` block 0: terminology 0.316, case-based 1.000 →
`1 − (1 − 0.65×0.316)(1 − 1.0) = 1.000` for `F25.9`, while `Z71.42` on terminology evidence
alone lands at 0.274. Correct code first.

## 5. Four things happen before output

**Plausibility gate.** Codes the patient cannot have are dropped *before* ranking, so an
impossible code is never a block winner either. `V0003` is the perfect demonstration:
`E29.1` is *testicular* hypofunction and the patient is a 67-year-old woman. The system
scored it 1.000 and then threw it away — `"filtered_implausible": ["E29.1"]`. All three
physicians annotated it anyway. So I lose that code on the scoreboard and would make the
same call again; the same gate stopped `N41.0` acute prostatitis on a 34-year-old woman,
which is what prompted building it. ICD-10-CM does not carry sex/age edits in the Tabular
List — CMS publishes those separately in the Medicare Code Editor — so this is a small,
auditable keyword and code-range rule that only ever fires when the metadata is supplied.

**Thresholds.** A block's own winner must clear 0.50; any *extra* code for the same block
must clear 0.55, because a second code for one problem is a stronger claim than the first.
Both tuned on dev. If every candidate falls below threshold the system still returns its
single best guess rather than nothing, and lets the low score say so.

**Evidence selection.** If the terminology channel backed the code, its own matched line is
the evidence — it scored line by line, so it knows which line it was. If only the
case-based channel backed it, that channel matched a whole block and cannot discriminate
between lines, so the complaint line is used. This mattered: token overlap against the
matched block picked the referral line over the breast-lump complaint on `V0001`.

**Calibration.** The fused score is a similarity, not a probability, and the contract
promises a confidence — so it is mapped through a logistic (Platt, `C=100` by 5-fold dev
CV) to the observed probability of appearing in the reference set, and then *measured*
rather than asserted: Brier 0.059, ECE 0.063. Isotonic regression was tried first and
collapsed every prediction in a visit onto a handful of identical values — well calibrated
in aggregate (ECE 0.031) and useless for telling two suggestions apart, with 4 distinct
outputs against Platt's 65. Fused 1.000 is reported as 0.964.

Final output for `V0003`:

```json
{"visit_id": "V0003", "n_problem_blocks": 2,
 "predictions": [{"code": "F25.9", "score": 0.964,
                  "evidence": "תסמיני פסיכוזה לצד פרקים אפקטיביים משמעותיים"}]}
```

## 6. Three real test-set failures, which explain the score better than the score does

**`V0015` — the correct code was found and then suppressed.** Gold `F80.9`. Terminology
ranked `F80.9` *first* in its block at 0.536 → fused 0.65 × 0.536 = **0.348**, below the
0.50 emit threshold. The case-based channel had never seen the phrase and offered nothing
useful. The threshold was tuned on dev, where terminology-only evidence is usually wrong
(0.094 F1), so dev taught it to distrust exactly this situation. Right answer, discarded by
a correctly-tuned threshold.

**`V0033` — a plausible wrong neighbour.** Gold `N30.00` (cystitis). The case-based channel
retrieved `N10` (pyelonephritis) at 0.493 from a *different* stored phrase about fever and
flank pain. The note's finding line literally says `ללא סימני פיאלונפריטיס` — "no signs of
pyelonephritis". The negation penalty applies only inside the terminology channel, so the
case-based channel walked straight into the negated term. A known, fixable gap.

**`V0035` — right concept, wrong specificity.** Gold `F32.1` (single episode, moderate).
Predicted `F33.1` — *recurrent*, moderate. The note says
`אפיזודה דיכאונית מג'ורית יחידה` ("single major depressive episode"); the nearest stored
block said "recurrent episodes". One word apart, one code apart.

## 7. Where the score comes from

Full results and methodology are in [EVALUATION.md](EVALUATION.md). The design choices that
matter: a frozen 60/20/20 split by visit with everything fitted on train and dev and test
scored once; all three reference definitions (union, majority, strict) reported side by
side, because with no gold label a single number would be a choice disguised as a fact;
primary top-1 as the headline clinical metric, justified by the rank-1 unanimity;
leave-one-annotator-out as the comparison point instead of 1.0; and seen- versus
unseen-phrase strata at block level.

Headline on test against the majority reference: **micro F1 0.561, primary top-1 0.480,
against a human ceiling of 0.938.** Block top-1 is 1.000 on phrasing seen in training and
0.240 on unseen.

| component | contributes | measured |
|---|---|---|
| Segmentation | the problem decomposition and every evidence span | 509/510 block counts |
| Case-based | essentially all of the score | 1.000 seen / 0.167 unseen |
| Terminology | little score, but *independently* | 0.094 alone; lifts unseen 0.167 → 0.240 |
| Fusion + rules | primary top-1, exact set, calibration | micro F1 slightly down, macro up |

Fusion is not a free win, and the ablation says so: against the case-based channel alone it
improves macro F1 (0.471 → 0.505), primary top-1 (0.441 → 0.480) and exact set match
(0.324 → 0.343), but micro F1 drops (0.578 → 0.561) because the terminology channel also
contributes false positives.

The uncomfortable summary: **most of the headline number is the case-based channel
recognising phrases it has seen before.** The terminology channel is the part that would
still work on a note from a real clinic, and it is weak. That is why the unseen-phrase
column (0.240 top-1) is the number I would quote to anyone deciding whether to deploy this,
and why the report puts it under a heading saying it is the measurement that matters most
rather than burying it.

## 8. Alternatives I considered, and why they are not here

**Translate the note into English at query time, then retrieve in English.** Rejected for
the reasons in §2: translation direction quality, the auditability asymmetry, and the
engineering cost of putting a seq2seq model and PyTorch on the request path of an otherwise
torch-free 642MB image.

**Train a classifier on the ICD-10-CM codebook itself.** A classifier trained on the
codebook contains no more information than the codebook. With one description per class,
the learned weight vector for each class converges to an encoding of its own description —
a bi-encoder retriever with extra steps, plus a 98k-class output layer and a retrain on
every annual release. And the knowledge I am missing is not on the page: nothing in the
Tabular List or the Index says that burning plus frequency implies `N39.0`. The strongest
version of the idea is real — training over the hierarchy so codes borrow strength from
their relatives ([Song et al. 2019][song], generalized zero-shot ICD coding) lifts F1 on unseen
codes from ≈0 to 0.209 — but that is the same band as this system's unseen-phrase stratum
already reaches. Where a classifier is unambiguously right is with a *different corpus*:
millions of historically coded encounters, which is what [PLM-ICD][plm-icd]'s 0.58–0.60 micro-F1 on
MIMIC-III rests on. That is the production answer, and it is blocked here by having 510
notes and 498 labels, not by classification being the wrong idea.

**Multilingual biomedical embeddings ([SapBERT-XLM-R][sapbert]) as a third channel.** Not built. It
costs about 2GB of image and pulls PyTorch back into the runtime, and the error taxonomy
says the failures are not the paraphrase slips a better encoder fixes — 45.5% of test
blocks miss the category entirely, against 1.2% near-misses. It is still the first thing I
would try with more time.

**Back-translation to generate extra Hebrew phrasings — tested, and rejected on the
numbers.** The idea was sound in principle and targets a failure I had documented: Marian
gives exactly one Hebrew rendering per string, so a bad roll makes a code unreachable.
I round-tripped the whole terminology (`EN → HE → EN' → HE'` via `opus-mt-sem-en` and
`opus-mt-en-he`, both [OPUS-MT][opusmt]), producing 85,287 second renderings, and indexed them two ways — the main
description only, and every surface form. Dev terminology-only block top-1:

| arm | best cosine weight | dev block top-1 |
|---|---|---|
| shipped index | 0.65 | **0.0872** |
| + round-trip, all surface forms | 0.80 | 0.0805 |
| + round-trip, description only | 0.65 | 0.0671 |

Neither arm beat the baseline, so neither was adopted. The smaller addition did *worse*
than the larger one, which rules out document dilution as the explanation: the problem is
not that too much text was added, it is that the added text is wrong. Round-tripping
through two mediocre models compounds their errors instead of sampling paraphrases —
`זיהום בדרכי השתן` ("urinary tract infection") came back as `זיהום קוסינוס`, and the
`ספיסיס` I hoped would become `אלח דם` became `ספייס` instead. One block out of 149
separates the better arm from the baseline, so the fair verdict is that back-translation
did not help, not that it is harmful; either way it cost a second NMT model and a 48%
larger index for nothing.

## 9. Assumptions and limitations

- The notes are synthetic and heavily templated. 99.9% opener coverage will not survive
  real Hebrew clinical prose, and the explicit opener list is the first thing that would
  break. Everything downstream depends on it.
- Because problem phrase determines code exactly, **the absolute numbers overstate
  real-world performance.** The unseen-phrase stratum (0.240 top-1) is the closer estimate.
- Failures are not near-misses: of 156 test blocks, 53.2% correct, 45.5% wrong category,
  1.2% same-category or over-general. There is almost no near-miss structure for a
  hierarchy-aware metric to rescue, which also implies a better encoder is not the obvious
  fix.
- NMT errors in the Hebrew terminology are permanent and only spot-checked, never audited
  at scale.
- `M13.9` does not exist in FY2027 at all (*Polyarthritis, unspecified* is now `M13.0`),
  despite being one of the most-used annotated codes. The annotations were evidently made
  against an earlier release, so one code in 498 is unreachable by construction.
- Negation is a crude cue list, not a scope parser — and it is applied only in the
  terminology channel, which is how `V0033` happened.
- Sex and age are a coarse plausibility gate only, not the real CMS sex/age edits.
- A specialty-to-chapter prior was planned and is not implemented; `physician_specialty`,
  `encounter_type`, `visit_type` and `care_setting` are accepted by the API and ignored.
- Returning a best guess rather than nothing when everything is below threshold — on the
  assignment's own urinary example, a visibly wrong code at 0.07 — is a product decision I
  would want to make with a clinician rather than alone.
- No `excludes1`/`excludes2` or code-first convention enforcement, so the system can
  propose code pairs a real coder would reject.
- Single-visit scope, no patient history — though each patient appears exactly once here
  anyway.
- The scores are calibrated on 102 dev visits of synthetic text. On real notes they would
  need recalibrating before anyone trusted a threshold.

## 10. Related work

Two papers shaped the design directly.

**[Galperin, Schnapp & Elhadad (2022), "Cross-Lingual UMLS Named Entity Linking using UMLS
Dictionary Fine-Tuning", Findings of ACL 2022, 3380–3390][galperin]** is the closest prior
work that exists for this task — cross-lingual biomedical entity linking with **Hebrew as
the test language**, +8.9 F1 over the previous state of the art ([MDTEL][mdtel]). Two things
come from it: *translate the terminology offline rather than the mention* (§2,
`icd/translate_terms.py`), and *extend the dictionary with lay synonyms* (§2,
`icd/alphaindex.py`).

**[Borchert, Llorca, Roller, Arnrich & Schapranow (2024), "xMEN: a modular toolkit for
cross-lingual medical entity normalization", JAMIA Open 8(1):ooae147,
doi:10.1093/jamiaopen/ooae147][xmen]** supplied the
retrieval shape: lexical candidate generation followed by reranking, and the finding that
ensembling character n-gram TF-IDF with dense retrieval beats either alone
(`retrieve/terminology.py`). Only the lexical half is implemented here, and it is available
at all because the translation step puts the terminology in the same script as the query.

Three more were used to rule options out rather than to build anything.

**[BioELX (2026), "Context-Aware Cross-lingual Biomedical Entity Linking without
Task-Specific Supervision", Findings of EMNLP 2026][bioelx]** — translated-mention linking
averages R@1 38.0 on XL-BEL against 47.8 for direct cross-lingual linking. This is the
evidence against translating the note at query time (§8).

**[Huang, Tsai & Chen (2022), "PLM-ICD: Automatic ICD Coding with Pretrained Language
Models", ClinicalNLP @ NAACL 2022, 10–20][plm-icd]** — the standard supervised approach,
micro-F1 0.58–0.60 on MIMIC-III full. The right answer with a real corpus of coded
encounters, and unreachable with 510 notes and 498 labels (§0).

**[Song, Zhang, Sadoughi, Xie & Xing (2019), "Generalized Zero-shot ICD Coding"][song]**
(IJCAI 2020 as *Generalized Zero-Shot Text Classification for ICD Coding*) — training over
code descriptions plus the ICD hierarchy lifts F1 on unseen codes from ≈0 to 0.209. This is
the published ceiling for the "train a classifier on the codebook" idea, and the number
§8 is measured against.

**[Liu, Vulić, Korhonen & Collier (2021), "Learning Domain-Specialised Representations for
Cross-Lingual Biomedical Entity Linking", ACL 2021][sapbert]** — SapBERT-XLM-R, the dense
channel not built here and the first thing to try next (§8).

Tools and methods: [OPUS-MT / MarianMT][opusmt] for translation
(`Helsinki-NLP/opus-mt-en-he`, and `opus-mt-sem-en` in the rejected back-translation
experiment); BM25 as formulated by Robertson & Zaragoza (2009), *The Probabilistic Relevance
Framework: BM25 and Beyond*; and Platt (1999) scaling for score calibration.

[galperin]: https://aclanthology.org/2022.findings-acl.266/
[xmen]: https://pmc.ncbi.nlm.nih.gov/articles/PMC11671143/
[bioelx]: https://aclanthology.org/2026.findings-emnlp.1109/
[plm-icd]: https://aclanthology.org/2022.clinicalnlp-1.2/
[song]: https://arxiv.org/abs/1909.13154
[sapbert]: https://arxiv.org/abs/2105.14398
[mdtel]: https://academic.oup.com/jamia/article/27/10/1585/5903800
[opusmt]: https://aclanthology.org/2020.eamt-1.61/
