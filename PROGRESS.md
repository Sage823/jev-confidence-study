# Jev 与 Qwen3 置信度研究进度

COMP4901B Group 5 · 2026-12-18（香港时间）

**两轮正式实验和定量分析已完成。** 在五个基准上，Jev 的单次准确率最高，原始校准误差最低。对两个 Qwen3 模型，把采样从 5 次增加到 20 次，测试输出 token 约增至 4 倍，未观察到明确的投票准确率提升。若主要目标是投票准确率，当前证据支持优先采用 5 次预算。

## 收尾清单

- [x] [补充结果](results/SUPPLEMENT.md)包括分箱敏感性、校准集定阈值、四种置信度信号和反序分析。已整理 [8 张论文插图](results/figures/figures.pdf)及可复算的汇总表。
- [x] [资源用量](results/SUPPLEMENT.md#1-资源用量)已核对。正式采样使用 8 张 RTX 3090。两轮正式记录共计 11,974,878 个输入 token 和 43,417,720 个输出 token。
- [ ] 完成最终研究报告，说明采样解析偏差、推理模式差异和其他限制，确认成员贡献，并核对复现说明与交付文件。

## 1. 固定答案与原生置信度

SciQ、HellaSwag、MedMCQA、StrategyQA 和 MMLU 共计每模型 1,400 条校准记录、4,500 条原序测试记录、1,000 条配对反序记录。三个模型共 20,700 条预测。StrategyQA 使用带标签训练集的确定性重划分。准确率、校准和排序指标只在原序测试题上计算，各领域等权。反序记录用于检查选项顺序的影响。

| 指标 | Jev 1.14.0 | Qwen3-32B BF16 | Qwen3-8B BF16 |
|---|---:|---:|---:|
| 准确率 | 86.60% | 81.50% | 75.56% |
| 原始 ECE（10 个等宽区间） | 0.031 | 0.141 | 0.207 |
| 原始多分类 Brier | 0.188 | 0.314 | 0.439 |
| NLL，原始 → 域内温度校准 | 0.408 → 0.410 | 1.064 → 0.464 | 2.116 → 0.597 |
| 跨域校准 NLL | 0.416 | 0.473 | 0.619 |
| 正确性 AUROC | 0.869 | 0.843 | 0.800 |
| AURC | 0.040 | 0.067 | 0.111 |
| 每域保留最高置信度的 80% 时的错误率 | 7.53% | 12.08% | 18.53% |
| 反序后仍选相同答案 | 96.0% | 88.2% | 76.1% |
| 置信度至少 95% 却答错的题数（合计） | 45 | 408 | 679 |

Jev 相对 Qwen3-32B 的准确率高 5.10 个百分点（95% 区间 3.96 至 6.28），正确性 AUROC 高 0.0253（0.0070 至 0.0427）。温度校准明显降低了两个 Qwen3 模型的 NLL，Jev 在域内校准后略有上升。

[分领域结果](results/full/three-models.csv) · [模型间配对区间](results/full/paired-intervals.csv)

![分领域固定答案表现](results/full/comparison.png)

## 2. 采样预算

每个 Qwen3 模型使用相同的 500 道校准题和 1,000 道原序测试题，每题生成 20 次，共 60,000 次、43,047,267 个输出 token。三个预算使用同一序列的前 5、10、20 次。票数最高者胜出，平票按选项展示顺序决定。一致性是采样答案与原固定答案相同的比例，用于预测固定答案是否正确。

| 指标 | Qwen3-8B | Qwen3-32B |
|---|---:|---:|
| 严格解析成功数（含校准，每模型 30,000 次） | 26,726 | 29,119 |
| 允许 FINAL 后单个选项字母加粗后解析成功数 | 28,810 | 29,187 |
| 达到生成上限 | 260 | 112 |
| 20 次均有效的测试题数 | 807 | 795 |

下表限定两个模型均有 20 次有效答案的 **688 道共同测试题**，按领域等权。Jev 在同题上的单次准确率为 87.62%。Jev 相对 32B 的 20 次投票高 1.16 个百分点（−1.57 至 +4.06），区间跨零，尚不能据此判定两者等效。

| 指标 | Qwen3-8B | Qwen3-32B |
|---|---:|---:|
| 固定答案准确率 | 78.63% | 84.16% |
| 5 / 10 / 20 次投票准确率 | 84.31% / 84.32% / 83.98% | 86.46% / 86.76% / 86.46% |
| 20 减 5 次投票准确率（百分点） | −0.32 [−2.03, +1.21] | 0.00 [−1.33, +1.33] |
| 原生置信度 AUROC | 0.776 | 0.848 |
| 5 / 10 / 20 次一致性 AUROC | 0.751 / 0.756 / 0.767 | 0.803 / 0.809 / 0.852 |
| 20 减 5 次一致性 AUROC | +0.017 [+0.003, +0.032] | +0.049 [+0.008, +0.114] |
| 20 次一致性减原生 AUROC | −0.009 [−0.058, +0.040] | +0.005 [−0.045, +0.054] |

增加采样改善了一致性对正确答案的排序能力，但 20 次一致性相对原生置信度的优势仍不明确。

![采样预算与准确率、正确性排序](results/budget20/budget.png)

### 结果适用范围

- 共同题包括 HellaSwag 172 道、MedMCQA 50 道、MMLU 111 道、SciQ 156 道、StrategyQA 199 道。完整题的固定答案准确率高于不完整题，直接外推到全部测试题会有选择偏差。
- [事后放宽解析规则](results/budget20/alternate/)后共同题增至 915 道，仍未发现明确的投票增益。主表保留原规则。复核时在 [matched.csv](results/budget20/matched.csv) 选择 `parser=normalized`、`comparison=both`、`matched_through=20` 和 `domain=macro`。
- 两轮差值均在各领域内逐题配对重抽样 5,000 次，种子 4901，取 2.5% 和 97.5% 分位数，未校正多重比较。SciQ 共同题中 8B 和 32B 分别仅答错 2 和 4 题。单一标签重抽样无法计算 AUROC，各项有效次数见[区间表](results/budget20/intervals.csv)。

[解析覆盖和成本](results/budget20/coverage.csv) · [同题基线](results/budget20/shared-baselines.csv) · [Jev 与投票](results/budget20/jev-vs-vote.csv) · [平票与缺失分析](results/budget20/sensitivity.csv) · [置信度信号](results/budget20/signals.csv)

## 3. 如何复核

公开仓库提供汇总表、图和[脚本](scripts/comparison/)。以下命令面向持有实验数据的成员。公开副本不含题目、逐题预测、原始生成、采样快照、密钥或权重。原实验基于提交 `2bd80a8`。在仓库根目录使用 Python 3.11，安装项目依赖、NumPy 和 Matplotlib，保留 Python 断言。

固定答案分析需要 `data/frozen/all/items.jsonl` 及 `runs/{jev,q8,q32}-full/predictions.jsonl`。基础报告使用 200 次抽样，脚本另行计算上文的 5,000 次配对区间。

```bash
export PYTHONPATH=src
s=scripts/comparison
python -m jevstudy analyze runs/q32-full --extra-runs runs/q8-full runs/jev-full --out experiments/three-full/report.json --bootstrap-draws 200
python "$s/full_comparison.py" experiments/full-check
python "$s/plot_full.py" experiments/full-check
python "$s/freeze.py"
```

采样使用独立 Linux 环境（vLLM 0.10.2、PyTorch 2.8.0、Transformers 4.55.4）。模型快照版本见 `generate.py`，从 `HF_HOME` 加载。温度 0.6，top-p 0.95，top-k 20，最多生成 4,096 个 token。以下为原始分片配置，仅在需要重新生成时运行。

```bash
export VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
CUDA_VISIBLE_DEVICES=4,5 LIMIT=0.55 python "$s/generate.py" q8 0 2
CUDA_VISIBLE_DEVICES=6,7 LIMIT=0.55 python "$s/generate.py" q8 1 2
CUDA_VISIBLE_DEVICES=0,1,2,3 LIMIT=0.90 python "$s/generate.py" q32 0 1
```

已有 `runs/large/` 原始生成时，从下方快照步骤开始。若已有主分析及 alternate 目录下的 `q8-scores.gz` 和 `q32-scores.gz`，可跳过前三条 Python 命令。仍需冻结题目和固定预测。

```bash
python "$s/collect.py"
python "$s/snapshot20.py"
python "$s/alternate20.py"
dir=experiments/large/final
for target in "$dir" "$dir/alternate"; do
  for script in matched_large intervals20 sensitivity20 versus20 signal20; do
    python "$s/$script.py" "$target"
  done
done
python "$s/plot20.py" "$dir"
```
