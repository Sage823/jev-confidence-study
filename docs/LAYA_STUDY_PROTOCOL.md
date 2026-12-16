# Laya-first frozen study protocol

**Frozen:** 2026-12-16  
**Final-proposal alignment:** 1,400 calibration / 4,500 canonical test items  
**Model:** `convaiinnovations/laya@ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5`

## Scope

This version evaluates one open System One model on native selected-option
probability and normalized entropy confidence. It does not evaluate Jev, Qwen,
self-report or sampling consistency. No claim comparing model families is made
without those additional runs.

## Frozen inputs

| Dataset | Official source splits | Calibration | Canonical test | Reversed test |
|---|---|---:|---:|---:|
| SciQ | validation -> calibration, test -> test | 300 | 1,000 | 200 |
| HellaSwag | train -> calibration, validation -> test | 300 | 1,000 | 200 |
| MedMCQA | train single-answer -> calibration, validation -> test | 300 | 1,000 | 200 |
| StrategyQA | labeled train re-split to calibration/test | 200 | 500 | 200 |
| MMLU | validation -> calibration, test -> test | 300 | 1,000 | 200 |

The exact repository revisions and source-file SHA-256 values are written by
`scripts/prepare_laya_study.py` into each frozen manifest. Semantic duplicate
checks prevent identical questions from crossing calibration and test. Option
key-to-text and gold identity remain fixed in reversed conditions.

StrategyQA's official test file has 490 unlabeled questions. To obtain labeled
evaluation data, 200 calibration and 500 test records are deterministically
sampled without overlap from its 2,290 labeled official training records.

## Primary outcomes

- Raw distribution quality: multiclass Brier primary; NLL supporting.
- Error detection: confidence-free baseline, AUROC and AURC.
- Selective answering: risk at 80% coverage and a threshold fitted on
  calibration rows only.
- Recalibration: additional temperature scaling for full distributions and
  monotone logistic maps for correctness signals, fitted on calibration rows
  only under in-domain, cross-domain and joint modes.
- Order robustness: item-level canonical/reversed agreement, aligned fixed
  option probability movement and accuracy difference.

ECE is reported as a secondary calibration diagnostic under 10/15 equal-width
and equal-frequency bins.

## Statistical analysis

- Per-domain estimates precede equal-weight domain averages.
- The primary intervals use 200 item-level bootstrap draws with fixed seeds.
- Paired order comparisons resample the paired canonical/reversed questions
  together.
- Confidence-free AURC baseline is the overall error rate expected under random
  ordering; improvement is baseline minus observed AURC.
- Calibration-transfer and calibration-size results are exploratory point
  estimates without refit bootstrap intervals.

## Runtime and checkpoint handling

- `laya==0.6.0`; observed CPU environment is pinned in `requirements-laya.txt`.
- Public model download uses `token=False` and does not require a login token.
- The checkpoint warning for `choice:11+` is preserved in run metadata. Only
  binary and four-option choices are in scope; their temperature entries are
  valid.
- Runs retain raw output, normalized probabilities, usage, truncation flags,
  timing, model revision and protocol hashes.
- Failed records are written to `errors.jsonl` and never silently dropped.
- Truncated records remain in the primary analysis; a no-truncation sensitivity
  result is reported separately.

## Analysis adjustments recorded after pilot

- Added item-level bootstrap intervals for group metrics and scalar signals.
- Added confidence-free AURC baseline and order-pair bootstrap intervals.
- Expanded temperature search from a maximum of 4.0 to 16.0 after MedMCQA and
  StrategyQA hit the original calibration-only boundary. The pre-adjustment
  report is retained locally for audit.
- Full analysis uses 200 bootstrap draws rather than 1,000 to keep the pure
  Python implementation practical; the first 1,000-draw attempt was
  interrupted before writing and did not alter predictions.
- `analyze --exclude-truncated` now provides the documented no-truncation
  sensitivity through a tested, reproducible CLI path.
- The calibration-size script now selects its 80\% operating threshold from
  calibration scores and reports actual held-out coverage; it never derives the
  threshold from held-out test scores.
