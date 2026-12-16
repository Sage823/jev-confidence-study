# Laya-first confidence study: complete plan

**Date:** 2026-12-16  
**Status:** completed on 2026-12-16. The frozen protocol is in
[`LAYA_STUDY_PROTOCOL.md`](LAYA_STUDY_PROTOCOL.md). Raw runs and the research
report remain in the Git-ignored `runs/` and `experiments/` directories.

## 1. Goal and boundary

Build one complete, local, reproducible study around Laya before paying for or integrating Jev.

This first version does **not** claim to be a Jev-versus-LLM experiment. It asks whether one
open system-one model gives useful probabilities across domains, whether held-out
recalibration helps, and whether its answers remain stable when options are reordered.
Laya and Jev can be compared only after Jev has run on the same frozen items.

The Laya-first study contains no generated text, self-report, or repeated reasoning samples.
Its signals are native selected-option probability and normalized entropy confidence.

## 2. Feasibility result already observed

The smoke test used only a toy question and is not empirical evidence.

- Isolated environment: Python 3.11.15 with `laya==0.6.0`.
- Runtime: `torch==2.15.0+cpu`, `transformers==5.27.1`.
- Model: `convaiinnovations/laya`, English encoder checkpoint.
- Cached checkpoint revision observed: `ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5`.
- First download plus load: about 69 seconds.
- Cached CPU load: about 6.8 seconds.
- CPU inference: about 0.12 seconds for a binary item and 0.16 seconds for a four-option item.
- The Red Planet example returned B with probabilities A=.0203, B=.8740, C=.0723, D=.0334.
- The penguin example returned Yes=.8034, No=.1966.

The runtime warns that the checkpoint's `choice:11+` temperature is invalid and is clamped.
This project uses only two- and four-option choices. Their configured temperatures
(`choice:2` and `choice:3-5`) are valid. Preserve the warning, record the exact config, and
limit claims to binary/four-option tasks.

An expired Hugging Face login token interfered with public download. Public unauthenticated
loading works by setting `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` and passing `token=False`. Do not
read or print credentials.

The ignored `.venv/` is only the exploratory environment. Final instructions must pin and
recreate the environment rather than treating this one machine as reproducible.

## 3. Architecture

```text
licensed source rows
        -> normalize schema, split, option order, hashes
        -> frozen item JSONL + manifest
        -> model adapter (Laya; Jev later)
        -> standardized prediction JSONL + raw output + metadata
        -> calibration / metrics / order analysis
        -> per-domain tables, figures, case IDs, report
```

The analysis layer must not import Laya. A model adapter converts provider-specific output
into the common record. Adding Jev later therefore means adding another adapter and run,
not rewriting calibration or metrics.

Every model run stores:

- frozen input SHA-256 and run ID;
- package, checkpoint, source revision, hardware and configuration;
- answer, original probabilities, normalized probabilities and raw response;
- latency, token usage, truncation, parse/schema failures and warnings;
- protocol hash and timestamp.

## 4. Research questions

### L1 — Raw reliability

How accurate and calibrated is Laya's native probability within each domain?

Primary measure: held-out multiclass Brier score. Supporting measures: multiclass NLL,
accuracy and equal-width/equal-frequency ECE sensitivity.

### L2 — Error detection and selective answering

Does selected-option probability or entropy better identify incorrect answers, and how much
can the model safely answer at a fixed coverage?

Primary measure: AURC and its improvement over confidence-free selection. Supporting
measures: correctness AUROC, risk at 80% coverage, and test risk/coverage using a threshold
chosen only on calibration rows.

### L3 — Recalibration and transfer

Does additional post-hoc calibration improve held-out probability quality in-domain, and
does a map learned on other domains transfer?

Primary comparison: change in multiclass Brier score under:

- raw probabilities;
- temperature scaling fitted on the same domain;
- temperature/scalar maps fitted on the other domains;
- maps fitted on all domains.

Laya's shipped temperatures are part of the raw condition. The project's temperature scaling
is an explicitly separate additional post-hoc map fitted on calibration data.

### L4 — Option-order stability

When option display order is reversed, how often does the selected key change and how do
aligned probabilities and correctness change?

Report item-level answer agreement, aligned probability movement, accuracy difference, and
the subset whose correctness flips. Aggregate accuracy alone is insufficient.

## 5. Frozen experiment design

Use the counts printed in the final submitted proposal:

| Dataset | Domain/input | Calibration | Canonical test |
|---|---|---:|---:|
| SciQ | Science; no support passage | 300 | 1,000 |
| HellaSwag | Everyday continuations | 300 | 1,000 |
| MedMCQA | Single-answer medicine | 300 | 1,000 |
| StrategyQA | Binary multi-hop | 200 | 500 |
| MMLU | Multi-subject knowledge | 300 | 1,000 |
| Total | | 1,400 | 4,500 |

Also create reversed-order versions of 200 fixed canonical test items per domain (1,000
additional test records). Keep key-to-text and gold identity fixed. Calibration records stay
canonical.

Before seeing real test results:

1. Verify the exact source repository, revision, split, license and redistribution terms.
2. Record source URLs, revisions and file hashes.
3. Normalize options, labels and question text.
4. Remove exact and semantic duplicates within and across splits according to a written rule.
5. Freeze item IDs, options, gold keys, ordering and permutation membership.
6. Separate calibration and test by semantic duplicate checks.
7. Record expected counts and abort on mismatch.

Do not treat pinned IDs as proof that pretraining contamination is absent. State that
contamination cannot be ruled out.

## 6. Analysis plan

### Calibration fitting

- A scalar logistic map maps one signal (native probability or entropy confidence) to
  `P(fixed answer is correct)`.
- Temperature scaling maps the full option distribution.
- Fit only on calibration rows. Never choose a map or hyperparameter using test labels.
- Report raw and calibrated estimates separately.
- Use nested calibration subsets (for example 50/100/300 rows where available) to check
  whether conclusions depend on calibration size.

### Reporting

- Per domain first; equal-weight domain macro average second.
- Pooled results, if shown, never replace per-domain results.
- 95% paired bootstrap intervals resample items, retaining order variants together.
- Define primary metrics before the full run. Treat extra domains, bins and comparisons as
  secondary/exploratory and label multiple comparisons.
- Inspect fixed, preselected case categories: confident errors, uncertain correct answers,
  and canonical-versus-reversed disagreements.

### Failure policy

- Log every schema failure, invalid probability, truncation and runtime warning.
- Do not silently drop failed items.
- Decide before the full run how severe truncation is reported and whether a sensitivity
  analysis excluding it is needed.
- Preserve the checkpoint warning and note that conclusions apply only to the configurations
  tested (binary and four-option choices in this plan).

## 7. Execution phases and gates

### Phase 0 — Feasibility smoke

**State:** passed.

Acceptance: the pinned package imports; the classic English checkpoint downloads; binary and
four-option choices return valid distributions; no repository files or secrets change.

### Phase 1 — Freeze protocol and code boundaries

Acceptance:

- this plan becomes the experiment protocol after review;
- questions, primary metrics, counts and failure policy are fixed;
- old 3,000/900 defaults are marked superseded or made configurable;
- the Laya environment is separately reproducible.

Output: protocol + configuration, before real benchmark results are viewed.

### Phase 2 — Implement the Laya adapter

Add a small local adapter with an injectable engine. Map typed choices to the common schema.
Pin the checkpoint revision. Capture raw output, the temperature warning/config and usage.
Add an optional dependency group and `run-laya`/smoke CLI.

Acceptance:

- fake-engine unit tests cover correct/wrong answers, reordered keys, invalid keys,
  probabilities, truncation and warnings;
- a real three-item smoke produces schema-valid records;
- all original tests still pass;
- analysis code contains no Laya import.

### Phase 3 — Data pilot

Audit and prepare only 20–50 items per domain. Run one process to completion and inspect the
item manifest, split separation, duplicates, option mapping, truncation and output shape.

Acceptance:

- every source field maps correctly;
- calibration and test are disjoint and reproducible;
- reverse pairs preserve answer text/gold identity;
- failures are visible and explainable.

Do not start the full run until this gate passes.

### Phase 4 — End-to-end pilot and analysis audit

Run the small pilot through Laya, standardized records, both signals, calibration only on
calibration rows, all main metrics, order analysis and a compact report.

Acceptance:

- changing test labels cannot change fitted parameters;
- hand-checked items agree with software metrics;
- raw and calibrated values are distinct;
- missing signals and failures remain visible;
- report clearly says “pilot”; no empirical claims are made at this scale.

### Phase 5 — Freeze, then full Laya run

Freeze code/config hashes and run calibration plus canonical/reversed test items. Resume
must never duplicate completed items.

Acceptance:

- expected item counts are exact;
- no unexplained missing/duplicate records;
- all truncations/warnings are counted;
- rerunning a fixed subset reproduces the stored answers and probabilities;
- raw logs, manifests and environment details are complete.

### Phase 6 — Statistical analysis and figures

Generate per-domain tables, transfer tables, reliability diagrams, risk-coverage curves,
paired bootstrap intervals, calibration-size curves and item-level order analysis. Select
cases using fixed rules rather than cherry-picking.

Acceptance:

- every result is reproducible from raw predictions in one command;
- point estimates, uncertainty and denominators appear together;
- primary outcomes and exploratory findings are clearly separated.

### Phase 7 — Conclusion and limitations

Write a conclusion matrix for L1–L4: supported, not supported, uncertain, or infeasible, with
the evidence that would falsify each claim. Include contamination, interface limitation,
single-model scope and warning/config limitations.

The complete Laya version is finished only when another machine can follow the README to
recreate the environment, obtain licensed data, reproduce the main table/figure and audit
the result from raw records.

## 8. When to add Jev

Do not decide during adapter work. Decide after the Laya study is complete, using four
questions:

1. Is there a specific remaining claim that Laya alone cannot answer?
2. Can Jev use the same frozen items and equivalent typed request?
3. Is the current pinned Jev version and budget documented and accessible?
4. Will the paired analysis answer the question better than adding more Laya analyses?

If yes, add Jev as another adapter and model ID. Run it on the same items, preserve its raw
responses/version/cost, and report Laya-versus-Jev paired differences. Never merge Jev outputs
into Laya records or claim a comparison before both have run.

## 9. Teaching interaction

Each work session uses one small loop:

1. state one goal in plain language;
2. make one bounded change or run;
3. show the smallest useful piece of output;
4. teach one concept for 5–8 minutes;
5. ask one check question and wait for the answer.

Code dumps, multiple new metrics and several unresolved choices are not delivered at once.
The user can say “听不懂”, “换个例子”, “继续” or “停一下” at any point.
