# Additional analyses for the Jev and Qwen3 comparison

The report draws on existing saved predictions. The scripts here do not call a model. Analysis tested with Python 3.13.5, NumPy 2.1.3 and Matplotlib 3.10.0. The original inference environments appear in Appendix A.

## Draw Figures 1 and 2 from included data

From the repository root, run

    python -m pip install -r analysis/requirements.txt
    python analysis/plot.py

[plot.py](plot.py) reads the three aggregate tables `agreement.csv`, `review.csv` and `differences.csv`. It writes [Figure 1](../results/figures/overview.pdf) and [Figure 2](../results/figures/changes.pdf). Use `python scripts/comparison/paper_figures.py` for the [supplementary token plot](../results/figures/08-tokens.pdf) and the other supplementary plots. These commands run offline once the requirements are installed.

## Recompute the tables with full saved runs

From the repository root with the three saved runs available, run

    python analysis/review.py --refit
    python analysis/agreement.py
    python analysis/plot.py

This requires runs/{jev,q32,q8}-full/predictions.jsonl produced by the original study protocol, including calibration, canonical and reversed items in matching order. Raw model responses, item predictions, benchmark text and credentials are omitted. Append `--runs-dir /path/to/runs` to either analysis command to use predictions stored elsewhere. Use `--refit` with [review.py](review.py) for new predictions. Without it the script uses the supplied temperatures and checks the original test NLL. [agreement.py](agreement.py) evaluates native scores only. Leave Python assertions enabled. Both scripts overwrite their own aggregate tables in this directory.

Each run needs 1,400 calibration items, 4,500 original test items and 1,000 paired reversals. See the [experiment protocol](../PROGRESS.md) for inference and the separate sampling analysis. Each model uses the same frozen question IDs, option labels and answer keys. The 900 review slots are allocated within domains, retaining the top 80% by confidence with ties broken by input order.

## Outputs

- agreement.csv compares native confidence on the 3,310 questions with identical answer letters. Macro accuracy is a mean across domains. The 195 errors are a pooled count. Binary Brier uses only the chosen score and the correctness indicator.
- agreement_intervals.csv contains Jev minus each Qwen3 model on these items. It uses 5,000 paired bootstrap draws within the selected items of each task. This subset differs from the 321 common failures where the wrong letters can differ.
- review.csv includes native, target-domain and transferred scores per domain. The macro rows sum counts and average rates. Pooled error recall is caught divided by errors. retained_from_raw counts unchanged review slots.
- differences.csv reports paired differences in ECE, AUROC and pooled error recall. Values are fractions. Multiply ECE and recall differences by 100 for percentage points.
- shared.csv restricts the denominator to questions all three systems miss. Each queue is chosen using all questions within each domain before counting these shared mistakes.
- order.csv reports paired reversals and changes by correctness.
- temperature.csv gives fitted temperatures and test losses.

Each bootstrap replicate resamples items within each task with the same weights across systems and reconstructs the queues. The script uses 5,000 replicates and seed 4901. Temperature estimates stay fixed during resampling.
