# Approach

The system takes a Hebrew visit note, splits it into the individual problems the note
documents, and maps each one to an ICD-10-CM code with a score and the note line that
justifies it. Everything below follows from what the data turned out to be, so that is
where I started.

## What the data forced

Four findings shaped every later decision.

**The label space is far too sparse to classify.** There are 498 distinct codes across
510 annotated visits — roughly one example per label. Supervised multi-label
classification over the code space, which is what works on English discharge summaries
(PLM-ICD, BioBERT with label attention), is a non-starter at this scale. The task is
therefore concept normalization against the terminology, not classification. That
reframing is also what produces the evidence span the output contract asks for: if you
retrieve per problem, you know which text produced each code.

**There is no disagreement about the primary diagnosis.** The rank-1 code is identical
across all three physicians in 510 of 510 visits. Where they differ — 506 of 510
disagreement patterns are strict subset chains — it is only about *how many* secondary
problems to code. Not one disagreement is a specificity or laterality dispute. Pairwise
agreement is F1 0.956, Jaccard 0.935, and that is the ceiling any system is really
competing against, not 1.0.

**The notes are template-generated.** Each diagnosis is introduced by one of 11 "problem"
openers and followed (occasionally preceded) by one of 10 "finding" openers carrying a
test result or an assessment, plus 13 lines of pure boilerplate. I mined the openers from
all 600 notes without using any label, which gives 99.9% line coverage, and assigned
their roles by reading the Hebrew. There are exactly 950 problem openers across the 600
notes against 793 union codes in the 510 annotated visits: one problem opener per
diagnosis. Segmentation on that basis produces a block count equal to the annotated code
count on 509 of 510 visits.

**Problem phrase and code form a 1:1 bank.** 498 distinct problem phrases, 498 distinct
codes; a phrase determines its code exactly. This is the most important fact about the
dataset, because it means any system that remembers phrases will look excellent for the
wrong reason. It is why the evaluation reports seen- and unseen-phrase strata separately.

## The cross-lingual decision

The notes are Hebrew; ICD-10-CM is English. There were three credible options.

Translating each **note** into English and retrieving in English is the obvious one, and
it is the weakest. BioELX reports that linking translated *mentions* lands substantially
below direct cross-lingual linking for most languages, and it makes sense here: Hebrew
clinical shorthand such as `דפקים פריפריים מוחלשים` translates badly and has no sentence
context to help.

Translating the **terminology** into Hebrew once, offline, and matching Hebrew to Hebrew
is what I built. It is the recipe in Galperin et al. (Findings of ACL 2022), the closest
prior work there is — cross-lingual UMLS linking with Hebrew as the test language, +8.9
F1 over previous SOTA. ICD descriptions are well-formed noun phrases that translate
cleanly, unlike clinical shorthand. There is a second reason that matters as much:
character n-gram matching is worthless across scripts, and it is half of xMEN's winning
lexical-plus-dense ensemble. Getting the terminology into Hebrew is what makes it
available at all.

Multilingual biomedical embeddings (SapBERT-XLM-R) with no translation is the third
option and I did not build it. It costs about 2GB of image and pulls PyTorch into a
runtime that is otherwise torch-free, and the error analysis says the failures are not
the paraphrase slips a better encoder would fix. It is the first thing I would try with
more time.

Translation uses `Helsinki-NLP/opus-mt-en-he` (78M parameters) over 96,798 terminology
strings, about 25 minutes on CPU, at build time only. The output is committed so the
Docker image needs neither the model nor the network. The quality is mixed and the errors
are permanent once baked into the index: Marian hallucinates Latin tails on very short
inputs (`Dysuria` → `דיסוריהworld. kgm`, cleaned by dropping Latin runs absent from the
source so acronyms like EMG survive), drops modifiers, and occasionally produces nonsense
(`Impacted cerumen` → `ראשי עיר מושפעים`).

The failure mode that mattered most was subtler. NMT produces exactly one Hebrew
rendering per English string and is inconsistent about translating versus transliterating,
while clinical Hebrew uses both conventions. It rendered `Sepsis` as the transliterated
`ספיסיס` where the notes say the native `אלח דם`, and rendered `contact dermatitis`
natively as `דלקת עור` where the notes say `דרמטיטיס`. Retrieval was excellent when the
convention happened to align (`I47.1` at 0.81, `H61.21` at 0.92) and hopeless when it did
not. The fix was to fold in the ICD-10-CM **Alphabetic Index** — 38,689 English synonyms
across 15,369 codes, each translated — so most codes carry several Hebrew surface forms
and either convention can land. `A41.9` gains *Septicemia*; `D64.9` gains *hemoglobin
Low*, which is literally what the note says (`המוגלובין נמוך`). Dev terminology-only
block top-1 rose from 0.067 to 0.087 and top-5 from 0.168 to 0.188 — a modest gain, but
the structurally right move.

## Two channels, because neither is enough

The decisive observation is that many gold codes are clinical *inferences*, not surface
terms. `גוש חדש ברביע העליון-חיצוני של שד ימין` → N63.11 is near-literal, but
`צריבה ותכיפות במתן שתן` → N39.0 (*urinary tract infection*) shares no words with any ICD
description, and nor does `טסטוסטרון בוקר נמוך` → E29.1. Terminology retrieval therefore
has a structural ceiling here in any language: translating the dictionary fixes the script
mismatch, not the symptom-to-diagnosis gap.

So the system runs two channels per problem block and fuses them:

- **Terminology** (`retrieve/terminology.py`): BM25 over Hebrew word tokens for candidate
  generation, then character n-gram cosine over the shortlist. This reaches codes the
  system has never seen coded — the long tail — and is blind to the inferential leap.
- **Case-based** (`retrieve/casebased.py`): character n-gram kNN over problem blocks from
  previously coded visits, weighted by how many annotators agreed. This supplies exactly
  that leap, learned from the annotations, and is blind to phrasings absent from training.

They are combined with a noisy-OR rather than a weighted sum: either channel alone can
justify a code, and a code both like should outrank a code only one likes. The case-based
channel is also the realistic production story — a health system has millions of
historically coded visits, and learning phrase-to-code from them is what you would
actually do.

## Details worth knowing

Segmentation is explicit rather than learned, because it is what produces the evidence
span and it needs to be inspectable. Block-to-code alignment uses `annotation_rank`:
block *i* takes the rank-*(i+1)* code. I validated that by label consistency — 100% of
problem phrases map to a single code under this alignment, against 9.4% for a
within-visit shuffled control.

Parsing the FY2027 Tabular List needs 7th-character expansion: the annotations contain
`S53.401A`, which only exists once `<sevenChrDef>` extensions are applied and the stem is
X-padded. An early bug here silently dropped every leaf code needing *no* 7th character,
caught because `N39.0` went missing; it is regression-tested now.

Two findings about the annotations themselves. Six annotated codes (`G35`, `I31.3`,
`I42.0`, `I47.1`, `M72.2`, `R76.8`) are category-level codes that FY2027 subdivided, so
they are no longer reportable leaves — they stay indexed but marked non-billable and
mildly penalised, because physicians used them. And `M13.9` does not exist in FY2027 at
all (*Polyarthritis, unspecified* is now `M13.0`), despite being one of the most-used
annotated codes. The annotations were evidently made against an earlier release, so one
code in 498 is unreachable by construction.

Scores are calibrated with Platt scaling fit on dev. Isotonic regression was tried first
and collapsed every prediction in a visit onto a handful of identical values — well
calibrated in aggregate, useless for telling two suggestions apart. The regularisation
strength was chosen by 5-fold CV on dev. Since the contract promises a confidence, it is
measured (Brier, ECE) rather than asserted.

## Evaluation

Design choices are in [EVALUATION.md](EVALUATION.md) with the results. The ones that
matter: a frozen 60/20/20 split by visit with everything fitted on train and dev and test
scored once; all three reference definitions (union, majority, strict) reported side by
side, because with no gold label a single number would be a choice disguised as a fact;
primary top-1 as the headline clinical metric, justified by the rank-1 unanimity;
leave-one-annotator-out as the comparison point instead of 1.0; and seen- versus
unseen-phrase strata at block level, which is the measurement that actually separates
memorisation from generalisation.

Headline on test against the majority reference: micro F1 0.561 and primary top-1 0.480,
against a human ceiling of 0.938. Block top-1 is 1.000 on phrasing seen in training and
0.240 on unseen. The ablation shows the two channels doing what they were chosen for, and
also that fusion is not a free win — it improves macro F1, primary top-1 and the unseen
stratum, but micro F1 drops slightly because the terminology channel adds false positives.

## Assumptions and limitations

- The notes are synthetic and heavily templated. 99.8% segmentation accuracy will not
  survive real Hebrew clinical prose, and the explicit opener list is the first thing
  that would break. Everything downstream depends on it.
- Because problem phrase determines code exactly, **the absolute numbers overstate
  real-world performance**. The unseen-phrase stratum (0.240 top-1) is the closer
  estimate.
- Failures are not near-misses: of 156 test blocks, 53.2% correct, 45.5% wrong category,
  1.2% same-category or over-general. There is almost no near-miss structure for a
  hierarchy-aware metric to rescue, which also implies a better encoder is not the
  obvious fix.
- NMT errors in the Hebrew terminology are permanent and only spot-checked, never audited
  at scale.
- Negation is a crude cue list, not a scope parser.
- Sex and age are used only as a coarse plausibility gate (`nlp/plausibility.py`), added
  after the assignment's own urinary example returned `N41.0` (acute prostatitis) for a
  34-year-old woman. It is a small keyword and code-range rule, not the real CMS sex/age
  edits, which ship separately in the Medicare Code Editor rather than in the XML.
- A specialty-to-chapter prior was planned and is not implemented; `physician_specialty`,
  `encounter_type`, `visit_type` and `care_setting` are accepted by the API and ignored.
- When every candidate falls below threshold the system still returns its single best
  guess rather than nothing, relying on the low score to say "no idea" — on the urinary
  example, a visibly wrong code at 0.07. Whether that beats returning nothing is a
  product decision I would want to make with a clinician.
- No `excludes1`/`excludes2` or code-first convention enforcement, so the system can
  propose code pairs a real coder would reject.
- Single-visit scope, no patient history — though each patient appears exactly once here
  anyway.
