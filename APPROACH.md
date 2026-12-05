# Approach

> **NOTE TO THE AUTHOR — DELETE THIS BLOCK BEFORE SUBMITTING.**
>
> The assignment asks for this section *in your own words*, and says explicitly that it
> cares more about understanding your reasoning than about polished wording. So this
> file is deliberately left as **notes, not prose**: every factual claim below is
> verified and carries a pointer to the code or report that produced it, but the
> narrative is yours to write.
>
> Suggested structure: the data findings that forced the design → why classification was
> rejected → why two channels → what you would do differently with more time. Aim for a
> page. Keep the numbers, cut the bullet formatting.

---

## 1. What the data turned out to be

All verified by direct inspection; see `scripts/mine_openers.py`, `tests/test_segment.py`,
`tests/test_pipeline.py`.

- 600 visits, 510 annotated by 3 physicians, 90 unannotated.
- **498 distinct codes across 510 annotated visits** — about one example per label.
- **The rank-1 code is identical across all three physicians in 510/510 visits.**
  Disagreement is never about *which* diagnosis is primary.
- **506/510 of the disagreement patterns are strict subset chains**: annotators differ
  only on *how many* secondary problems to code. Not one disagreement is a specificity
  or laterality dispute (0/101 resolve at the 3-character category level).
- Human pairwise F1 = **0.9564**, Jaccard = **0.9346** (`human_ceiling.pairwise_agreement`).
- The notes are **template-generated**: each diagnosis is introduced by one of 11
  'problem' openers, followed (sometimes preceded) by one of 10 'finding' openers
  carrying a test result or an assessment, plus 13 boilerplate lines. 99.9% line
  coverage from mined openers.
- There are **exactly 950 problem openers across the 600 notes**, and 793 union codes
  across the 510 annotated visits — one problem opener per diagnosis.
- **Problem phrase ↔ code is a 1:1 bank**: 498 distinct problem phrases, 498 distinct
  codes. A phrase determines its code exactly.

## 2. Why not a classifier

- ~1 training example per label makes supervised multi-label classification over the
  code space (PLM-ICD, BioBERT + label attention) a non-starter, however well it works
  on MIMIC with tens of thousands of notes.
- So the task is **concept normalization / entity linking against the terminology**, not
  classification. That framing is also what produces the required evidence span.

## 3. The cross-lingual decision (the main one)

The notes are Hebrew; ICD-10-CM is English. Three options were considered:

| Option | Verdict |
|---|---|
| Translate the **note** to English, retrieve in English | **Rejected.** [BioELX](https://arxiv.org/html/2605.27380) reports linking *translated mentions* lands substantially below direct cross-lingual linking for most languages. Hebrew clinical shorthand (`דפקים פריפריים מוחלשים`) translates badly and has no sentence context to help. |
| Translate the **terminology** to Hebrew once, offline, match Hebrew-to-Hebrew | **Chosen.** This is the recipe in [Galperin et al., Findings of ACL 2022](https://aclanthology.org/2022.findings-acl.266/), the closest prior work there is — cross-lingual UMLS linking *with Hebrew as the test language*, +8.9 F1 over prior SOTA. ICD descriptions are well-formed noun phrases that translate cleanly. |
| Multilingual biomedical embeddings (SapBERT-XLM-R), no translation | **Implemented behind the same interface, off by default.** See §6. |

Second-order reason the chosen option matters: character n-gram lexical matching is
**worthless across scripts**, and it is half of [xMEN](https://academic.oup.com/jamiaopen/article/8/1/ooae147/7933297)'s
winning ensemble. Getting the terminology into Hebrew is what unlocks it.

Translation: `Helsinki-NLP/opus-mt-en-he`, 78M params, 96,798 terminology strings in the
end, ~25 min on CPU. Quality issues, handled in `translate_terms.clean()`:
- Marian hallucinates Latin tails on very short inputs (`'Dysuria'` → `'דיסוריהworld. kgm'`).
  Latin runs are dropped unless they also occur in the source, so acronyms like EMG and
  HIV survive.
- Occasional dropped modifiers (`'Acute atopic conjunctivitis'` loses *atopic*).
- Outright nonsense on rarer terms (`'Impacted cerumen'` → `'ראשי עיר מושפעים'`).
- These errors are **baked into the index permanently** — the honest cost of this option.

**The failure mode that mattered most, and the fix.** NMT produces exactly *one* Hebrew
rendering per English string, and it is inconsistent about whether to translate or
transliterate — while clinical Hebrew uses both. It rendered `Sepsis` as the
transliterated `ספיסיס` where the notes say the native `אלח דם`, and conversely rendered
`contact dermatitis` natively as `דלקת עור` where the notes say `דרמטיטיס`. Retrieval was
excellent whenever the convention happened to match (`I47.1` → 0.81, `H61.21` → 0.92) and
hopeless when it did not.

The fix was to add the **ICD-10-CM Alphabetic Index** (`icd/alphaindex.py`): 38,689
English synonyms across 15,369 codes, each translated, so most codes carry several
Hebrew surface forms and either convention can land. `A41.9` gains *Septicemia*, `D64.9`
gains *hemoglobin Low* — which is literally what the note says (`המוגלובין נמוך`). This
lifted dev terminology-only block top-1 from 0.067 to 0.087 and top-5 from 0.168 to
0.188. A modest gain in absolute terms, and the right structural move.

## 4. Architecture: two channels covering each other's blind spot

The decisive observation: **many gold codes are clinical inferences, not surface terms.**

| Note text | Gold | Lexically reachable? |
|---|---|---|
| `גוש חדש ברביע העליון-חיצוני של שד ימין` | N63.11 *Unspecified lump in the right breast, upper outer quadrant* | yes, near-literal |
| `צריבה ותכיפות במתן שתן` | N39.0 *Urinary tract infection, site not specified* | **no** — shares no words |
| `טסטוסטרון בוקר נמוך` | E29.1 *Testicular hypofunction* | **no** |
| `הגעה לקבלת חיסון עונתי` | Z23 *Encounter for immunization* | partially |

So terminology retrieval has a **structural ceiling here, in any language**. Translating
the dictionary fixes the *script* mismatch, not the *symptom→diagnosis* gap. Hence:

| Channel | Supplies | Blind to |
|---|---|---|
| **Terminology** (`retrieve/terminology.py`) — BM25 then character n-gram cosine over the Hebrew-side FY2027 index | codes never seen coded; the 498-code long tail | the symptom→diagnosis leap |
| **Case-based** (`retrieve/casebased.py`) — character n-gram kNN over problem blocks from previously coded visits | exactly that leap, learned from the annotations | phrasings absent from training |

Fused with a **noisy-OR** (`retrieve/fuse.py`) rather than a weighted sum: either channel
alone can justify a code, and a code both like should outrank a code only one likes.

The case-based channel is also the realistic production story — a health system has
millions of historically coded visits, and learning phrase→code from them is what you
would actually do.

## 5. Pipeline details worth defending

- **Segmentation is explicit, not learned** (`nlp/segment.py`). Openers were *mined*
  from all 600 notes (label-free, `scripts/mine_openers.py`) so none could be missed;
  their roles were assigned by reading the Hebrew. Validation: the block count equals
  the union code count on **509/510** visits. The 4–5 mismatches are visits where all
  three physicians skipped a third documented problem — annotator incompleteness, not a
  segmentation error.
- **Block→code alignment** uses `annotation_rank`: block *i* takes the rank-*(i+1)* code.
  Validated by label consistency — **100% of problem phrases map to a single code** under
  this alignment, against **9.4%** for a within-visit shuffled control.
- **Evidence selection** picks the block line with the greatest token overlap against the
  matched terminology term, falling back to the complaint line. The diagnosis is often
  named in the *finding* line (`EMG מראה נוירופתיה היקפית`), not the complaint.
- **7th-character expansion** was essential: the annotations contain `S53.401A`, which
  only exists once `<sevenChrDef>` extensions are applied and the stem is X-padded. An
  early bug here silently dropped every leaf code that needed *no* 7th character —
  caught because `N39.0` went missing. Regression-tested in `tests/test_icd.py`.
- **Category-level codes are indexed but marked non-billable** and mildly penalised.
  Six of the annotated codes (`G35`, `I31.3`, `I42.0`, `I47.1`, `M72.2`, `R76.8`) are
  codes FY2027 subdivided, so they are no longer reportable leaves — yet physicians used
  them, so they must stay reachable.
- **`M13.9` does not exist in FY2027 at all** (Polyarthritis, unspecified is now
  `M13.0`). It is one of the most-used annotated codes. The annotations were evidently
  made against an earlier release: 1 of 498 codes is unreachable by construction.
- **Score calibration** by isotonic regression fit on dev. The output contract promises a
  confidence, so it is measured (Brier / ECE in `reports/evaluation.json`) rather than
  asserted.

## 6. The dense channel, and why it is off

`retrieve/dense.py` exposes SapBERT-XLM-R behind the same `Channel` interface, disabled
by default (`C2D_DENSE=0`).

- Reasoning: its main benefit is paraphrase robustness, which on *this* data overlaps
  with what the case-based channel already provides; it costs ~2GB of image and pulls
  PyTorch into the runtime.
- The decision rule was set in advance: enable it only if the error analysis showed
  paraphrase misses dominating.
- **What the analysis actually showed** (`reports/error_analysis.json`): of 156 test
  blocks, 53.2% correct, **45.5% wrong category**, and only 1.2% near-misses
  (same-category or over-general). So the failures are not paraphrase slips that a
  better encoder would nudge into place — they are cases where nothing lexical connects
  the note to the right code at all.
- That cuts both ways, and I want to be straight about it. It means the dense channel
  would not fix a *near-miss* problem, because there is no near-miss problem. But
  whole-category misses on unseen phrasing are exactly the regime where a biomedical
  dense retriever has the most headroom, so this measurement does **not** vindicate
  leaving it off as cleanly as I expected. Enabling and measuring it is the first thing
  I would do with more time — the interface is already there.

## 7. Evaluation design

Full results and commentary in [EVALUATION.md](EVALUATION.md). The design choices:

- **Frozen 60/20/20 split** by visit id, pinned seed, committed (`splits.json`).
  Fusion weights, thresholds and the calibrator are chosen on **dev** with the case
  memory fit on **train only**; test is scored once with the memory fit on train+dev.
- **All three reference definitions reported side by side** (union / majority / strict).
  With no single gold label, reporting one number would be a choice disguised as a fact,
  and the spread between the columns *is* the completeness axis the physicians disagree
  on.
- **Primary top-1 accuracy** as the headline clinical metric, justified by the 510/510
  rank-1 unanimity.
- **Hierarchical partial credit** from the FY2027 tree, to separate "wrong body system"
  from "right concept, wrong laterality".
- **Leave-one-annotator-out human ceiling** as the comparison point rather than 1.0.
  (Caveat to state: holding one of three annotators out leaves two, so the majority and
  strict references coincide in that computation.)
- **Seen- versus unseen-phrase strata at block level** — the measurement that matters
  most here, because the 1:1 phrase bank means the case-based channel is near-exact on a
  phrase it has seen and nearly blind on one it has not. **~49% of test blocks have
  their exact phrase in train+dev; ~51% do not.** Reporting only the pooled number would
  hide this entirely.
- **Ablations**: terminology-only, case-based-only, fused, uncalibrated.

## 8. Limitations to state plainly

- The notes are **synthetic and highly templated**. Segmentation accuracy of 99.8%
  will not survive contact with real Hebrew clinical prose, and the explicit opener list
  is the first thing that would break. Everything downstream depends on it.
- The 1:1 phrase↔code bank means **absolute numbers here overstate real-world
  performance**; the unseen-phrase stratum is the closer estimate.
- NMT errors in the Hebrew terminology are permanent and unaudited at scale — only
  spot-checked.
- Negation handling is a crude cue list (`is_negated`), not a proper scope parser.
- **Sex and age are used** only as a coarse plausibility gate
  (`nlp/plausibility.py`), added after the assignment's own urinary example returned
  `N41.0` (acute prostatitis) for a 34-year-old woman. It is a small keyword and
  code-range rule, not the real CMS sex/age edits, which ship separately in the Medicare
  Code Editor rather than in the Tabular List XML.
- A **specialty→chapter prior was planned and is not implemented**; `physician_specialty`,
  `encounter_type`, `visit_type` and `care_setting` are accepted by the API and ignored.
- When every candidate falls below threshold the system still returns its single best
  guess rather than an empty list, relying on the low calibrated score to convey "no
  idea". On the urinary example that means a visibly wrong code at 0.07 confidence.
  Whether that is better than returning nothing is a product decision I would want to
  make with a clinician.
- No `excludes1` / `excludes2` or `code-first` convention enforcement, so the system can
  propose code pairs a real coder would reject.
- Single-visit scope: no patient history, though `patient_id` is unique per visit here
  anyway.

## 9. What has and has not been verified

Verified end to end on this machine:
- `pytest` — 42 tests.
- `python -m c2d.evaluation.run_eval` end to end; `EVALUATION.md` is generated from
  `reports/evaluation.json`, not written by hand.
- A clean `git clone` + `scripts/build_artifacts.py` + `pytest` + a live API, proving the
  three committed artifacts plus the CDC download are sufficient.
- `docker compose build --no-cache`. The container rebuilds the terminology index from
  scratch and reproduces the host's numbers exactly (`BM25 matrix (98479, 47605)`,
  char n-gram vocabulary 118,252) — so the determinism fix in `icd/alphaindex.py` holds
  across Windows and Linux.
- Image contents, inspected via `docker export`: 642 MB, all five artifacts present,
  `data/raw/` stripped, and **no torch, transformers or sentencepiece** in the runtime
  layer.

- `docker compose up --build -d` — the documented one-command path. `/health` answered
  within ~5s reporting the same 98,479 codes and 632 case blocks as the host, `/version`
  reported FY2027, and the container's `HEALTHCHECK` reached `healthy` in ~10s.
- Predictions through the container match the host exactly: V0001 → `N63.11` @ 0.964,
  the three-problem V0002 → `G60.9`, `M47.812`, `G62.9`, and the urinary example for a
  34-year-old woman correctly reports `N41.0` under `filtered_implausible`. `/segment`,
  `/predict/batch` and the 422 on an empty note all behave. Hebrew survives the round
  trip as correct UTF-8 (verified at the byte level — `d7 92 d7 95 d7 a9` = גוש; both
  PowerShell 5.1 and a cp1252 console mis-*display* it, which is a client artifact, not
  a server one).
- **Offline operation**, the constraint that actually mattered: a container started with
  `--network none` has no `IPAddress` at all and cannot resolve DNS
  (`socket.gaierror: Temporary failure in name resolution`), yet `/predict` inside it
  returned `M25.511` (*Pain in right shoulder*) @ 0.906 for `כאב בכתף ימין` — right code,
  right laterality, no network.

Nothing material is left unverified. The one environmental note: Docker Desktop needs
WSL2 installed (`wsl --install` + reboot) or it will build images but hang starting
containers, and it does not auto-start after a reboot. It ran fine with Docker's default
~2 GB memory limit.

A defect this testing did find: `.dockerignore` originally let the locally built
`artifacts/*.joblib` into the build context, and `build_artifacts.py` skips any artifact
already present — so the first image silently shipped the index from the developer's
machine instead of rebuilding it. `.dockerignore` now mirrors `.gitignore` and allows
only the three committed artifacts through.
