# Jev and Qwen3 confidence study

COMP 4901B · Group 5 · Reproducibility package for the six-page ACL report (V4)

We evaluate the probability assigned to the selected answer on five multiple-choice benchmarks. We measure how closely those probabilities track correctness and how many errors a reviewer can find by checking the bottom 20% of answers within each benchmark.

## Reproduce the paper on a CPU

From this directory, Python 3.11–3.13 can rebuild the tables and run the tests offline using only the standard library. Keep Python assertions enabled.

```bash
python reproduce.py --tables-only
python -m unittest discover -s tests
```

To also draw both figures, use a fresh virtual environment. The following commands work on Linux and macOS. On Windows use `.venv\Scripts\python.exe` in place of `.venv/bin/python`.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
```

The commands write CSVs under `results/tables/` and vector PDFs under `results/figures/`. No model weights, GPU, credentials, network requests or downloads are needed once the two plotting dependencies are installed. The reference plotting run used Python 3.13.5. A clean rerun of the tables alone does not require those packages.

| Native model | Accuracy | ECE | Correctness AUROC | Errors identified in 900 reviews |
|---|---:|---:|---:|---:|
| Jev 1.14.0 | 86.60% | 3.10% | .869 | 327 / 564 |
| Qwen3-32B | 81.50% | 14.11% | .843 | 394 / 804 |
| Qwen3-8B | 75.56% | 20.65% | .800 | 436 / 1,073 |

Each task has equal weight in the first three metrics. Review recall pools counts. On 3,310 identical answers, the models share 195 mistakes. Another 126 questions have different wrong answers. Of all 321 shared errors the three review lists capture 180, 127 and 110 respectively.

## Where each result comes from

| Report | Generated file | Source |
|---|---|---|
| Table 1, Table 7 | 01_native.csv, 07_domains.csv | Per-task sums, concordant pairs, bin residuals and review counts |
| Table 2 | 02_bands.csv | Pooled counts and score sums in seven descriptive intervals |
| Table 3 | 03_reversal.csv | Paired losses, repairs and switches between wrong answers |
| Table 4 | 04_signals.csv | Task AUROC on 684 items with every required signal |
| Table 5 | 05_temperature.csv | Raw scores and two fits. The reference model is native Jev |
| Tables 6 and 8 | 06_datasets.csv, 08_tokens.csv | Pinned datasets and recorded input/output counts |
| Sections 4.3, 4.4, 4.6 | controls.csv, voting.csv | Agreement, shared errors and 688 complete voting cases |
| Figures 1 and 2 | overview.pdf, changes.pdf | `analysis/plot.py` reads the statistical summaries under `analysis/` |

CSV files retain full precision. Fields ending in `_pct` are percentages. Bounds in Table 2 are probabilities. Intervals include their lower endpoint, with 1.0 included in the last interval. Use half-up rounding to match displayed percentage ties. Tables may include columns beyond the printed paper.

## What the offline run verifies

`aggregates/fixed_stats.csv` holds 45 rows covering 3 models, 5 domains and 3 calibration settings. Each ECE residual is the sum of confidence minus correctness in one of ten equal-width bins. The sum of absolute residuals divided by the task size gives ECE. AUROC divides twice the number of concordant pairs, with one point per tie, by twice the number of positive-negative pairs. NLL and multiclass Brier use loss sums over all examples. `reproduce.py` cross-checks these computations against the separate evaluation summaries and checks principal reported values. Table 2 uses different bins from ECE.

The release contains aggregate statistics only. The offline commands use saved fit results, matched subsets and interval estimates. Rebuilding per-item rankings, refitting temperatures and resampling intervals requires saved runs or new model evaluations. See [full reproduction instructions](REPRODUCE.md), [model and compute record](RUN_RECORD.md), [prompts](prompts/) and [configuration](configs/study.json). The full path includes billable requests.

Study code derives from [the project repository](https://github.com/Sage823/jev-confidence-study) at analysis revision `1bcd6a710243b8359f42363c132e08bd3fa78dcd`. The submission adds V4 aggregation, model launch instructions, explicit prompt templates and offline verification. It excludes benchmark text, raw predictions and traces, API credentials, model files, caches and unrelated experiments.
