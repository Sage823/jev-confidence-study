# Jev and Qwen3 confidence study

See [实验进度与结果 · 2026-12-18](PROGRESS.md) for the five-domain comparison
of Jev 1.14.0, Qwen3-8B and Qwen3-32B, the 60,000-generation sampling study,
limitations and remaining work. [Aggregate results](results/) and
[analysis scripts](scripts/comparison/) accompany the summary.

[Supplementary results and GPU / token usage](results/SUPPLEMENT.md) ·
[Eight paper figures (PDF)](results/figures/figures.pdf) ·
[Individual PDF and PNG files](results/figures/)

## Earlier Laya study

This repository contains the original Jev/Qwen confidence-study scaffold and a
completed **Laya-first** local study. Laya was used first so the protocol, data
handling, probability extraction, calibration analysis and order-robustness
tests could be validated without API charges.

The final Laya run used `laya==0.6.0` and the pinned English checkpoint
`convaiinnovations/laya@ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5` on CPU.

Benchmark records, model weights, API keys and raw predictions stay local.
Local artifacts belong under the ignored `data/`, `runs/`
and `experiments/` directories.

## Reproduce the Laya study

Use Python 3.11. On Windows CPU, the observed package set is recorded in
`requirements-laya.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-laya.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"

.\.venv\Scripts\python.exe scripts\prepare_laya_study.py `
  --out data\frozen --pilot-out data\pilot\items.jsonl `
  --pilot-per-domain 10 --seed 4901

.\.venv\Scripts\python.exe -m jevstudy run-laya `
  --input data\pilot\items.jsonl --out runs\laya-pilot `
  --model-id convaiinnovations/laya `
  --revision ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5 --device cpu

.\.venv\Scripts\python.exe -m jevstudy validate runs\laya-pilot
.\.venv\Scripts\python.exe -m jevstudy analyze runs\laya-pilot `
  --out experiments\pilot-report.json --bootstrap-draws 100
```

After the pilot passes, use a fresh run directory for the full frozen input:

```powershell
.\.venv\Scripts\python.exe -m jevstudy run-laya `
  --input data\frozen\all\items.jsonl --out runs\laya-full `
  --model-id convaiinnovations/laya `
  --revision ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5 --device cpu
.\.venv\Scripts\python.exe -m jevstudy validate runs\laya-full
.\.venv\Scripts\python.exe -m jevstudy analyze runs\laya-full `
  --out experiments\full-report.json --bootstrap-draws 200
.\.venv\Scripts\python.exe scripts\render_laya_report.py `
  experiments\full-report.json --out experiments\results --figures
.\.venv\Scripts\python.exe scripts\calibration_learning_curve.py `
  runs\laya-full\predictions.jsonl `
  --out experiments\calibration-learning-curve\results.json
```

The full protocol and its deviations are documented in
[`docs/LAYA_STUDY_PROTOCOL.md`](docs/LAYA_STUDY_PROTOCOL.md).

## Reduced Laya-versus-Qwen comparison

The paired comparison replaces the initially planned Qwen3-8B with the locally
available Qwen3-4B-Instruct Q4 model because no suitable GPU was available. It
uses the same frozen Laya items and is documented in
[`docs/QWEN4_REDUCED_PROTOCOL.md`](docs/QWEN4_REDUCED_PROTOCOL.md).

```powershell
.\.venv\Scripts\python.exe scripts\build_qwen_subset.py
# Start a local Ollama server serving qwen3:4b-instruct, then:
.\.venv\Scripts\python.exe scripts\run_qwen4_ollama.py `
  --input data\qwen-reduced\core-items.jsonl `
  --sampling-input data\qwen-reduced\no-sampling.jsonl `
  --out runs\qwen4-core --samples 20 --workers 8
.\.venv\Scripts\python.exe scripts\add_qwen4_samples.py `
  --run runs\qwen4-core --sampling-input data\qwen-reduced\sampling-items.jsonl `
  --out runs\qwen4-complete --samples 20 --workers 8
```

This is a reduced pilot comparison: four option probabilities, one self-report
and sampling on 60 records, not a replacement for Qwen3-8B/BF16.

## Qwen3-8B BF16

The [Qwen3-8B protocol](docs/QWEN8_PROTOCOL.md) gives the pinned GPU setup,
paired pilot and expanded subsets, parser checks, and interrupted-run resume
instructions.

## Test and offline check

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The synthetic simulator remains useful for pipeline tests:

```powershell
.\.venv\Scripts\python.exe -m jevstudy simulate --out runs/demo
.\.venv\Scripts\python.exe -m jevstudy validate runs/demo
.\.venv\Scripts\python.exe -m jevstudy analyze runs/demo --out runs\demo\report.json
```

Synthetic output is always labelled and is not empirical evidence.

## Data, model and scope boundaries

- Exact source revisions, split choices, licenses and SHA-256 values are written
  into the frozen-data manifests.
- StrategyQA official test questions have no labels. Its calibration and test
  records are a deterministic split of the labeled official training data; this
  is reported as a limitation, not described as official test.
- Raw benchmark rows are downloaded into the Hugging Face cache and normalized
  under ignored `data/`; neither location is committed.
- The pinned Laya checkpoint warns that its `choice:11+` temperature is invalid.
  This study tests only binary and four-option choices, whose configured
  temperatures are valid.
- The current first version evaluates Laya only. It cannot support a claim that
  Laya outperforms Jev or Qwen.

## Other model adapters

The original Jev HTTP and local Qwen adapters remain available:

```powershell
python -m jevstudy run-jev --input data\all\items.jsonl `
  --out runs\jev-pilot --model jev-1.14.0 --limit 2
python -m jevstudy run-qwen --input data\all\items.jsonl `
  --out runs\qwen8-pilot --model-id Qwen/Qwen3-8B `
  --revision MODEL_COMMIT --samples 5 --limit 2
```

`run-jev` requires `TYPESAFE_API_KEY` and sends billable requests. Qwen requires
model weights and suitable hardware. Experimental outputs and tuning logs stay
outside Git; only source, tests and reproducibility instructions are tracked.
