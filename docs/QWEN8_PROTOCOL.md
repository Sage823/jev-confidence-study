# Qwen3-8B BF16 comparison

Use Linux, Python 3.11, and a BF16-capable GPU with at least 24 GB of free
VRAM. The pilot used a single NVIDIA RTX A6000. The following installation
pins the Qwen inference and data libraries used in the pilot.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e . transformers==4.51.3 accelerate==1.6.0 \
  tokenizers==0.21.1 safetensors==0.5.3 huggingface_hub==0.30.2 \
  jinja2==3.1.6 filelock==3.18.0 numpy==2.1.3 pyarrow==20.0.0 matplotlib==3.10.1
python -m pip install laya==0.6.0
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

python scripts/prepare_laya_study.py --seed 4901
python scripts/build_qwen_subset.py --pilot
```

## Engineering pilot

The pilot takes four calibration items, four canonical test items, and two
reversed test items per domain. Both reversed items have canonical counterparts.
Each domain contributes one of those pairs to the sampling check. This yields
50 paired input records and 50 generation attempts across 10 sampled records.

```bash
revision=b968826d9c46dd6066d109eabc6255188de91218
python -m jevstudy run-qwen --input data/qwen8-pilot/core-items.jsonl \
  --sampling-input data/qwen8-pilot/sampling-items.jsonl --samples 5 \
  --compare-greedy --model-id Qwen/Qwen3-8B --revision "$revision" \
  --out runs/qwen8-bf16-pilot
python -m jevstudy run-laya --input data/qwen8-pilot/core-items.jsonl \
  --revision ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5 --device cpu \
  --out runs/laya-qwen8-pilot

python -m jevstudy validate runs/qwen8-bf16-pilot
python scripts/summarize_qwen_pilot.py runs/qwen8-bf16-pilot
python -m jevstudy analyze runs/qwen8-bf16-pilot --extra-runs runs/laya-qwen8-pilot \
  --out experiments/qwen8-pilot/report.json --bootstrap-draws 200
python scripts/render_laya_report.py experiments/qwen8-pilot/report.json \
  --out experiments/qwen8-pilot --figures
```

Qwen fixes each answer by softmax over the single A/B/C/D continuation logits
after the non-thinking chat prompt, or over A/B for binary questions. Yes and
No remain option texts in the binary benchmark. A separate greedy generation
over the same prompt checks agreement and formatting compliance. Self-report
asks about the already fixed answer with a 24-token generation cap. Samples
use thinking mode, temperature 0.6, top-p 0.95, top-k 20, and a 512-token cap.
The seed is derived from 4901 and the original item ID, plus the sample
index. The canonical and reversed copies therefore share random seeds. Parsing
requires a final option marker in the answer after any thinking trace.
The pilot audit reports invalid draws at and below the token cap. Its post-hoc
Markdown check counts how many additional draws would parse after stripping
bold formatting from the final option letter. The primary parser and counts
retain the original output contract.

For a repeat check, rerun the same command using a fixed subset of unchanged
pilot rows and the same diagnostic flags. Then pass its directory as
`--repeat` to `summarize_qwen_pilot.py` to compare exact option logits,
probabilities, fixed answers, and sampled traces. Run metadata contains the
input and output digests, code commit, Python and inference versions, model
revision, device map, dtype, maximum context window, and batch size. Each
prediction retains item provenance, raw outputs, elapsed time, and token use.

For an interrupted local Qwen run, repeat the original command in the same
checkout and runtime with `--resume`. Previously written predictions and
errors stay in the run and only unfinished cases are evaluated. The CLI holds
an exclusive lock while writing. Use a new run to retry cases recorded as
errors. The hosted Jev route retains its separate no-retry policy.

## Expanded comparison

`python scripts/build_qwen_subset.py --expanded` freezes a seeded selection
from the same 6,900 records. It has 40 calibration, 100 canonical test, and
20 matched reversals per domain. Select the canonical members of the reversed
set first, then fill the remaining canonical slots from the other test rows
in the seeded order. This gives 500 canonical test questions and 800 records
total. The fixed sampling file has 10 calibration items and five reversal
pairs per domain. A 20-generation run yields nested 5/10/20 budgets.

The first expanded pass uses `--samples 0` with `data/qwen8-expanded/core-items.jsonl`
for Qwen and the same core file for Laya.

```bash
python scripts/build_qwen_subset.py --expanded
revision=b968826d9c46dd6066d109eabc6255188de91218
python -m jevstudy run-qwen --input data/qwen8-expanded/core-items.jsonl \
  --model-id Qwen/Qwen3-8B --revision "$revision" --samples 0 \
  --out runs/qwen8-bf16-expanded
python -m jevstudy run-laya --input data/qwen8-expanded/core-items.jsonl \
  --revision ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5 --device cpu \
  --out runs/laya-qwen8-expanded
python -m jevstudy analyze runs/qwen8-bf16-expanded --extra-runs runs/laya-qwen8-expanded \
  --out experiments/qwen8-expanded/report.json --bootstrap-draws 200
python scripts/render_laya_report.py experiments/qwen8-expanded/report.json \
  --out experiments/qwen8-expanded --figures
```

Report canonical multiclass Brier and
NLL before and after calibration, plus native-confidence AUROC and AURC. The
paired accuracy difference and reversal agreement provide context for the
confidence results. Report per-domain estimates first and equal-weight macro
estimates second. Use the existing calibration-only fits. Treat calibration
transfer intervals without full bootstrap refits as exploratory. Only report
sampling results for runs with preserved traces and visible parse denominators.

The engineering pilot is too small to settle cross-model rankings. StrategyQA
uses a reproducible split of labeled training rows because the official test
set has no labels. Benchmark exposure during pretraining is unknown. Retain
the Laya truncation flags and the checkpoint warning for the out-of-scope
longer Choice format. See the [frozen protocol](LAYA_STUDY_PROTOCOL.md) for
the dataset revisions, licensing, and supported option counts.
