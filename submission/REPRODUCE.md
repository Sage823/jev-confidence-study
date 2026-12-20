# Full evaluation from model outputs

Use the [offline route](README.md) to check the published results without model access. The optional instructions below use Linux, Bash, Python 3.11 and CUDA. Start in a fresh copy of this directory. Keep the reference archive unchanged. Full rescoring replaces the aggregate CSVs in the working copy. Each code block assumes the same shell and working directory. Run each environment separately because their PyTorch versions differ.

## 1. Prepare inputs

Read the source licenses and obtain access to the pinned public datasets. This step downloads the public snapshots and prepares 6,900 evaluation records. The data environment is a suggested compatible installation. The fixed and sampling version records are in [RUN_RECORD.md](RUN_RECORD.md).

```bash
export PYTHONPATH="$PWD/src"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export OPENBLAS_NUM_THREADS=1
python3.11 -m venv .venv-data
.venv-data/bin/python -m pip install -r requirements/data.txt
.venv-data/bin/python scripts/prepare_data.py --seed 4901
sha256sum data/frozen/all/items.jsonl
```

Compare the checksum with `frozen_sha256` in `configs/study.json`. The fixed runner checks it before inference.

## 2. Record the three fixed decisions and distributions

Only the Jev command sends questions to an external provider and incurs API charges. Use the public benchmark inputs only. Supply a current TypeSafe credential through the process environment. The following example reads it without echoing or placing it in shell history. Each completed record is checkpointed. A rerun resumes at the first missing record.

```bash
read -rsp "TypeSafe key " TYPESAFE_API_KEY
export TYPESAFE_API_KEY
.venv-data/bin/python scripts/fixed.py jev
unset TYPESAFE_API_KEY
```

Download the two pinned model snapshots using the fixed runner. Keep the same HF_HOME for the sampling environment.

```bash
python3.11 -m venv .venv-fixed
.venv-fixed/bin/python -m pip install -r requirements/fixed.txt
CUDA_VISIBLE_DEVICES=0 .venv-fixed/bin/python scripts/fixed.py q8
CUDA_VISIBLE_DEVICES=0,1,2,3 .venv-fixed/bin/python scripts/fixed.py q32
```

The reproduction runner uses one sequential writer per model to keep the frozen order. The original experiment parallelized this stage as recorded in RUN_RECORD.md. Scheduling and numerical rounding can change latency, tied predictions and outputs. Expect each file under `runs/{jev,q32,q8}-full/predictions.jsonl` to have 6,900 lines.

## 3. Recompute the fixed comparisons

With the three full prediction files available, these commands also work without new inference. Keep assertions enabled. The bootstrap can take several minutes.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis/review.py --refit
.venv/bin/python analysis/agreement.py
.venv/bin/python analysis/export.py
.venv/bin/python analysis/plot.py
.venv/bin/python scripts/freeze.py
```

The review script computes calibrated and native scores, reversal counts, common errors and uncertainty. The agreement script computes same-answer controls and paired intervals. Export computes the seven confidence bands and task sufficient statistics. The freeze script checks alignment and creates the 1,500 sampling inputs in `data/large/items.jsonl`. Use the sampling stage below before reporting a complete new experiment.

## 4. Generate reasoning samples

Run on eight available RTX 3090 GPUs or hardware with sufficient memory. This invokes 60,000 reasoning draws. The commands use two workers for 8B and one for 32B. Each worker saves its outputs locally. For a resumed run, use the same model and shard arguments.

```bash
python3.11 -m venv .venv-sampling
.venv-sampling/bin/python -m pip install -r requirements/sampling.txt
export VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
export VLLM_HOST_IP=127.0.0.1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
CUDA_VISIBLE_DEVICES=4,5 LIMIT=0.55 .venv-sampling/bin/python scripts/generate.py q8 0 2 & p1=$!
CUDA_VISIBLE_DEVICES=6,7 LIMIT=0.55 .venv-sampling/bin/python scripts/generate.py q8 1 2 & p2=$!
CUDA_VISIBLE_DEVICES=0,1,2,3 LIMIT=0.90 .venv-sampling/bin/python scripts/generate.py q32 0 1 & p3=$!
wait "$p1" && wait "$p2" && wait "$p3"
```

## 5. Recompute all results

After all workers finish successfully, use the CPU analysis environment. This command also works directly from a complete saved run with the frozen inputs, three fixed prediction files and original worker records under `runs/large/`.

```bash
.venv/bin/python scripts/rescore.py
```

The script validates and parses raw reasoning responses, recomputes all aggregate files, runs both bootstrap analyses and generates the tables and figures. It calls `reproduce.py --new-run` to avoid enforcing historical performance on new predictions. External services may retire versions. Hardware, inference engines and model changes can alter results even with pinned seeds. Do not distribute the newly generated data, credentials, runs, virtual environments, experiment outputs or downloaded weights.
