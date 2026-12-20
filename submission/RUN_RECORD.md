# Recorded experiment

## Data and task

The five Hugging Face dataset commits, files and license references appear in [configs/study.json](configs/study.json). See [scripts/prepare_data.py](scripts/prepare_data.py) and [src/jevstudy/prepare.py](src/jevstudy/prepare.py) for preprocessing, deduplication and deterministic selection. No model training took place.

| Task | Calibration source | Test source | Calibration | Test | Reversed pairs |
|---|---|---|---:|---:|---:|
| SciQ | validation | test | 300 | 1,000 | 200 |
| HellaSwag | train | validation | 300 | 1,000 | 200 |
| MedMCQA | train | validation | 300 | 1,000 | 200 |
| StrategyQA | labeled train | disjoint labeled train | 200 | 500 | 200 |
| MMLU | validation | test | 300 | 1,000 | 200 |

The original choice order uses a seeded shuffle. A reversal changes the presentation sequence of labeled options, preserving the text associated with each letter. The 1,000 reversals repeat test questions and only enter the paired analysis. Calibration and test sets are disjoint. Sampling covers 100 calibration and 200 original test questions per task. The seed is 4901. Sampling draw j starts at zero and uses the first eight hexadecimal digits of the SHA-256 digest of UTF-8 `4901:{item_id}`, interpreted as an integer, plus j.

## Interfaces and prompts

**Jev.** TypeSafe, model `jev-1.14.0`, accessed 17 December 2026 UTC via POST to `https://api.typesafe.ai/v1/systemone`. See [request template](prompts/jev.json). No sampling or decoding overrides were supplied. Normalize the returned nonnegative option weights and read the probability of the provider's selected letter. Server hardware and internal inference settings are unknown. Recorded input price was USD 0.042 per million tokens. The estimate is 2,797,118 × 0.042 / 1,000,000 = USD 0.117478956, rounded to USD 0.1175. This input-based estimate covers 6,900 saved records and does not verify a bill or a future tariff.

**Qwen3.** Local unmodified BF16 weights, no quantization, adapters or fine-tuning. Exact revisions follow.

| Model | Hugging Face commit |
|---|---|
| Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| Qwen/Qwen3-32B | `9216db5781bf21249d130ec9da846c4624c16137` |

Render one user turn with the model chat template and generation prompt. Substitute question, ordered option text and the indicated instruction. Omit C and D for binary tasks. HellaSwag prefixes its context with `Complete the following context: `. The authoritative prompt builders are in [the Qwen adapter](src/jevstudy/adapters/qwen_local.py) and [the Jev adapter](src/jevstudy/adapters/jev_api.py).

- [Fixed scoring](prompts/fixed.txt) disables thinking. Apply softmax to logits for the valid single-letter continuation tokens, choosing the first maximum in display order. This step generates no answer tokens.
- [Verbal estimate](prompts/self_report.txt) substitutes the fixed letter for `{a}`, disables thinking and uses greedy decoding with at most 24 new tokens. Parse a finite decimal in [0,1].
- [Reasoning](prompts/reasoning.txt) enables thinking with temperature 0.6, top-p 0.95, top-k 20 and at most 4,096 new tokens. Read the final option after the thinking block. The main parser also accepts bold single letters. Each sequence of 20 yields nested budgets of 5, 10 and 20. Agreement scores the fixed answer, while voting selects the most frequent answer with display-order tie breaking.

## Hardware, timing and token usage

The Linux host had eight NVIDIA GeForce RTX 3090 cards. Fixed inference used Python 3.11.13, PyTorch 2.6.0+cu124, Transformers 4.51.3, Accelerate 1.6.0 and Tokenizers 0.21.1. Sampling used vLLM 0.10.2, PyTorch 2.8.0 and Transformers 4.55.4.

| Stage | Allocation | Records | Input | Output | Median latency per record |
|---|---|---:|---:|---:|---:|
| Jev | external API | 6,900 | 2,797,118 | 297,900 | 340 ms |
| 32B fixed | 4 GPUs for 800 records, 3 for 6,100 | 6,900 | 1,616,800 | 33,261 | 685 ms |
| 8B fixed | 4 concurrent single-GPU shards | 6,900 | 1,616,800 | 39,292 | 235 ms |
| 32B sampling | 1 worker on 4 GPUs | 30,000 | 2,972,080 | 19,345,482 | 66.72 s |
| 8B sampling | 2 workers on 2 GPUs each | 30,000 | 2,972,080 | 23,701,785 | 43.56 s |

**Runtime.** First-to-last record timestamps span approximately 597.4 seconds across the four concurrent 8B fixed shards. The two 32B fixed runs span 611.0 and 4,590.1 seconds separately. These windows omit startup and the tail of the last request. Sampling worker logs measured 24,499.3 seconds for 32B and 8,659.5 and 8,627.3 seconds for the concurrent 8B workers. The sampling timer begins after prompt preparation and model loading. Concurrent durations overlap. No end-to-end GPU-hour estimate is inferred.

Jev latency includes network time. Qwen fixed records include a separate verbal estimate. Sampling medians include queueing. The three latency measurements cover different operations. Fixed Qwen inputs per model comprise 746,300 scoring tokens and 870,500 verbal-estimate tokens. Only the latter generate tokens. The accounting includes calibration, original and reversal items, plus unparsed samples. Each 20-draw sequence is counted once. Pilots and duplicate retries are excluded. The total is 11,974,878 input and 43,417,720 output tokens, or 55,392,598 across different tokenizers.

## Estimation

Temperature scaling fits a single positive scalar per model and task by minimizing NLL on 301 logarithmically spaced temperatures from 0.25 to 16. The probability floor is 1e-15. Use target-task calibration labels for in-domain fitting or the other four tasks for cross-domain fitting. Original decisions stay fixed. Risk at 80% coverage retains each task's highest-scoring 80% with stable input-order ties. The alternative threshold experiment chooses an 80% cutoff on calibration data and applies it unchanged on test data.

The paired bootstrap resamples items within task 5,000 times with seed 4901 and uses percentile intervals. Review lists are rebuilt in each replicate. Intervals condition on saved outputs and fitted temperatures. A replicate without both classes has undefined AUROC. See the valid counts in the interval files. The 684-item signal comparison requires valid verbal estimates, while voting uses 688 questions. Both subsets favor items with parseable outputs.
