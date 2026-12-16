# Reduced Laya--Qwen3-4B comparison protocol

**Date:** 2026-12-16

## Scope and substitution

The final proposal's purpose is retained: compare a System One model with an
LLM confidence baseline on identical items, separate accuracy from uncertainty,
test recalibration/order/sampling budgets, and account for extra computation.
Jev is replaced by Laya. The proposed Qwen3-8B/BF16 and 32B conditions could
not run on available hardware, so this study is explicitly a reduced-scale
Qwen3-4B-Instruct Q4_K_M substitute. It cannot replace an 8B BF16 claim.

## Frozen subset

Per domain, select deterministically from the full Laya-frozen protocol:

- 20 calibration records;
- 20 canonical test records;
- 5 reversed test records, each paired to an included canonical record.

This is 100 calibration, 100 canonical test and 25 reversed test records (225
total). Sampling consistency uses 10 calibration plus one canonical/reversed
pair per domain: 60 records, each sampled 20 times (1,200 generations).

## Models and signals

- Laya: existing full-run predictions restricted to the same 225 records.
- Qwen: `qwen3:4b-instruct`, `Q4_K_M`, revision/digest recorded by Ollama,
  CPU only; non-thinking option scoring and self-report.
- Native probability: Qwen option-token top-log-probabilities renormalized over
  only the valid option keys. Laya returns its option distribution directly.
- Entropy confidence: `1 - H(P)/log K`.
- Self-report: separate request after the base answer is fixed.
- Sampling consistency: temperature .6, top-p .95, top-k 20, 20 seeds; valid
  direct-answer samples are compared with the fixed answer at 5/10/20. This is
  sampled-answer consistency, not a claim about hidden reasoning-chain identity.
- Majority vote is reported separately.

## Analysis

Use identical report code for both models: item-level bootstrap, per-domain and
equal-weight macro metrics, confidence-free AURC baseline, in-domain/cross/joint
calibration and canonical/reversed pairing. Missing or unparsable signals stay
visible as coverage counts. Results at this scale are exploratory because each
domain has only 20 canonical and 5 reversed paired test items; no per-domain
sampling estimate is treated as reliable.

## Recorded scale reduction

An initial 875-core/200-sampling attempt was stopped because CPU generation was
too slow and the first runner did not persist stages. Core and sampling stages
were then separated so core output was saved before sampling. The final
225/60 subset above is the only set used for reported comparison.
