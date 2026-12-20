"""Rebuild both new figures from the included aggregate data."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


root = Path(__file__).resolve().parent
dest = root.parent / "results" / "figures"
dest.mkdir(parents=True, exist_ok=True)


def read(name):
    with (root / name).open() as stream:
        return list(csv.DictReader(stream))


plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#a4acb3",
        "axes.titleweight": "bold",
        "axes.titlesize": 9.5,
        "axes.labelcolor": "#192937",
        "text.color": "#192937",
        "xtick.color": "#253741",
        "ytick.color": "#253741",
    }
)
models = ["jev", "q32", "q8"]
names = ["Jev", "Qwen3-32B", "Qwen3-8B"]
colors = ["#007360", "#284D97", "#AB4413"]
changes = read("differences.csv")
fig, axes = plt.subplots(1, 2, figsize=(6.4, 1.57))
fig.subplots_adjust(left=0.14, right=0.97, wspace=0.19, top=0.79, bottom=0.21)
for ax, key, title, lim, ticks in zip(
    axes,
    ["ece", "recall"],
    ["Change in calibration error (pp)", "Change in error recall (pp)"],
    [(-21, 13), (-2.75, 3.45)],
    [[-20, -10, 0, 10], [-2, -1, 0, 1, 2, 3]],
):
    ax.axvline(0, c="#535f68", ls="--", lw=0.8)
    for i, m in enumerate(models):
        (r,) = [
            r
            for r in changes
            if r["metric"] == key
            and r["first"] == m + "-in_domain"
            and r["second"] == m + "-raw"
        ]
        x, lo, hi = [100 * float(r[k]) for k in ("delta", "lo", "hi")]
        ax.errorbar(
            x,
            2 - i,
            xerr=[[x - lo], [hi - x]],
            color=colors[i],
            fmt="os^"[i],
            capsize=3,
            ms=4,
            lw=1.4,
        )
        ax.annotate(
            f"{x:+.2f}",
            (hi, 2 - i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=colors[i],
        )
    ax.set(
        xticks=ticks,
        xlim=lim,
        ylim=(-0.5, 2.5),
        yticks=[2, 1, 0],
        yticklabels=names if key == "ece" else [""] * 3,
    )
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color="#dee3e6", linewidth=0.5)
    ax.set_title(title)
fig.savefig(dest / "changes.pdf", metadata={"CreationDate": None})
rows = read("review.csv")
matched = read("agreement.csv")
fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.12))
fig.subplots_adjust(left=0.218, right=0.978, bottom=0.168, top=0.839, wspace=0.16)
for ax, metric, title, xlim, ticks in zip(
    axes,
    ["ece", "auc"],
    ["ECE (%) · lower is better", "AUROC · higher is better"],
    [(0, 26), (0.70, 0.93)],
    [[0, 5, 10, 15, 20], [0.7, 0.75, 0.8, 0.85, 0.9]],
):
    for i, m in enumerate(models):
        (full,) = [
            r
            for r in rows
            if r["model"] == m and r["domain"] == "macro" and r["fit"] == "raw"
        ]
        (same,) = [r for r in matched if r["model"] == m and r["domain"] == "macro"]
        for j, r in enumerate([full, same]):
            x = float(r[metric]) * (100 if metric == "ece" else 1)
            y = 6 - i - 4 * j
            ax.scatter(x, y, color=colors[i], marker="os^"[i], s=24, zorder=3)
            ax.annotate(
                f"{x:.2f}" if metric == "ece" else f"{x:.3f}",
                (x, y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
                color=colors[i],
            )
    ax.set(
        xlim=xlim,
        xticks=ticks,
        ylim=(-0.6, 6.6),
        yticks=[6, 5, 4, 2, 1, 0],
        yticklabels=["Jev", "32B", "8B"] * 2 if metric == "ece" else [""] * 6,
    )
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=2)
    ax.grid(axis="x", color="#e0e6ed", lw=0.65)
    ax.axhline(3, c="#bcc6ce", lw=0.7)
    ax.set_title(title, fontsize=8.6, pad=7)
for label, y in [("All items\n4,500", 5), (f"Identical\nanswers\n{int(same['n']):,}", 1)]:
    axes[0].text(
        -0.396,
        y,
        label,
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        transform=axes[0].get_yaxis_transform(),
    )
fig.savefig(dest / "overview.pdf", metadata={"CreationDate": None})
