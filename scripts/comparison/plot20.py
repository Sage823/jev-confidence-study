from pathlib import Path
import csv, sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

p = Path(sys.argv[1])


def read(name):
    return list(csv.DictReader((p / name).open(encoding="utf-8-sig")))


a = [
    r
    for r in read("matched.csv")
    if r["comparison"] == "both"
    and r["parser"] == "normalized"
    and r["matched_through"] == "20"
    and r["domain"] == "macro"
]
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
fig.subplots_adjust(left=0.09, right=0.93, top=0.71, bottom=0.21, wspace=0.29)
fig.text(
    0.04,
    0.91,
    "What changes when the sampling budget quadruples?",
    weight="bold",
    fontsize=17,
    color="#172c40",
)
fig.text(
    0.04,
    0.83,
    "Same "
    + a[0]["n"]
    + " questions at every budget   /   Five domains weighted equally",
    fontsize=11,
    color="#415369",
)
for i, (col, title, limits) in enumerate(
    [
        ("vote", "Majority-vote accuracy", (0.79, 0.90)),
        ("consistency", "Correctness AUROC from consistency", (0.70, 0.89)),
    ]
):
    axis = ax[i]
    for j, (model, color) in enumerate([("q8", "#B44922"), ("q32", "#00736B")]):
        y = [float(r[col]) for r in a if r["model"] == model]
        axis.plot(
            [0, 1, 2],
            y,
            lw=2.3,
            marker="o",
            markersize=7,
            color=color,
            label=["Qwen3-8B", "Qwen3-32B"][j],
        )
        for k, v in enumerate(y):
            axis.annotate(
                f"{v:.2%}" if not i else f"{v:.3f}",
                (k, v),
                xytext=(0, 10 if j else -19),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                color=color,
                weight="bold",
            )
    axis.set_title(title, weight="bold", fontsize=12, loc="left", pad=12)
    axis.set_xlim(-0.23, 2.23)
    axis.set_ylim(*limits)
    axis.set_xticks([0, 1, 2], ["5 samples", "10 samples", "20 samples"])
    axis.set_yticks(
        [0.80, 0.825, 0.85, 0.875, 0.90] if not i else [0.70, 0.75, 0.80, 0.85]
    )
    if not i:
        axis.yaxis.set_major_formatter(PercentFormatter(1, 1))
    axis.grid(axis="y", alpha=0.2)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, pad=6)
fig.legend(
    *ax[0].get_legend_handles_labels(),
    loc="lower center",
    frameon=False,
    ncol=2,
    bbox_to_anchor=(0.5, 0.005),
)
fig.savefig(p / "budget.png", dpi=165)
