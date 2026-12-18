import csv, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(sys.argv[1])
data = list(csv.DictReader((root / "three-models.csv").open(encoding="utf-8-sig")))
models = ["jev-full", "q32-full", "q8-full"]
colors = ["#00796B", "#2656A0", "#BF5524"]
names = ["Jev 1.14.0", "Qwen3-32B", "Qwen3-8B"]
fig, axes = plt.subplots(1, 3, figsize=(12, 5.4))
fig.subplots_adjust(left=0.125, right=0.97, top=0.74, bottom=0.16, wspace=0.23)
fig.text(
    0.035,
    0.915,
    "Confidence on 4,500 original-order test questions",
    size=19,
    weight="bold",
    color="#162637",
)
for j, (k, label, limits) in enumerate(
    [
        ("accuracy", "Accuracy ↑", (0.5, 1.01)),
        ("ECE10", "Calibration error ↓", (-0.01, 0.37)),
        ("AUROC", "Correctness AUROC ↑", (0.64, 1.01)),
    ]
):
    ax = axes[j]
    for i, m in enumerate(models):
        rows = [x for x in data if x["model"] == m]
        ax.scatter(
            [float(x[k]) for x in rows],
            [q + (i - 1) * 0.17 for q in range(6)],
            s=47,
            color=colors[i],
            label=names[i],
        )
    ax.axhspan(4.55, 5.45, color="#eaf1f6", zorder=-1)
    ax.set_xlim(limits)
    ax.set_ylim(5.5, -0.55)
    ax.set_yticks(
        range(6),
        (
            ["HellaSwag", "MedMCQA", "MMLU", "SciQ", "StrategyQA", "Macro mean"]
            if not j
            else [""] * 6
        ),
    )
    ax.set_title(label, fontsize=12, loc="left", weight="bold")
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    if not j:
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="upper left",
    bbox_to_anchor=(0.018, 0.9),
    ncol=3,
    frameon=False,
)
fig.text(
    0.035,
    0.038,
    "Each domain receives equal weight. Calibration error uses 10 equal-width bins. All confidence scores are uncalibrated.",
    fontsize=10,
    color="#44576b",
)
fig.savefig(root / "comparison.png", dpi=160)
