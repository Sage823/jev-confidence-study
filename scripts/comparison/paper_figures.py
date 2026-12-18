"""Build vector and raster figures using only public aggregate tables."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

root = Path(__file__).resolve().parents[2] / "results"
dest = root / "figures"
dest.mkdir(exist_ok=True)


def read(file, **filters):
    with (root / (file + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return [
            r
            for r in csv.DictReader(f)
            if all(r[k] == str(v) for k, v in filters.items())
        ]


def sub(name, **filters):
    return read("supplement/" + name, **filters)


def one(rows):
    (row,) = rows
    return row


models = ["jev", "q32", "q8"]
names = ["Jev 1.14.0", "Qwen3-32B", "Qwen3-8B"]
colors = ["#00786D", "#3156A4", "#BD5119"]
markers = ["o", "s", "^"]
domains = ["sciq", "hellaswag", "medmcqa", "strategyqa", "mmlu", "macro"]
labels = ["SciQ", "HellaSwag", "MedMCQA", "StrategyQA", "MMLU", "Mean"]
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#94A3B8",
        "axes.labelcolor": "#182D42",
        "text.color": "#182D42",
        "xtick.color": "#34485D",
        "ytick.color": "#34485D",
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "pdf.fonttype": 42,
        "lines.linewidth": 1.8,
        "lines.markersize": 5,
        "legend.frameon": False,
        "axes.axisbelow": True,
    }
)
book = PdfPages(dest / "figures.pdf", metadata={"CreationDate": None})


def canvas(n=1, h=3.4):
    fig, axes = plt.subplots(1, n, figsize=(7.65, h), squeeze=False)
    fig.subplots_adjust(left=0.09, right=0.965, top=0.74, bottom=0.20, wspace=0.35)
    for ax in axes[0]:
        ax.grid(axis="y", color="#E1E8EF", linewidth=0.65)
        ax.tick_params(length=3)
    return fig, axes[0]


def finish(fig, slug, title, note, legend=True):
    fig.text(0.034, 0.94, title, weight="bold", fontsize=12, va="center")
    if legend:
        handles = [
            Line2D([], [], color=c, marker=t, label=l)
            for c, t, l in zip(colors, markers, names)
        ]
        fig.legend(
            handles=handles[1:] if slug == "08-tokens" else handles,
            loc="upper left",
            bbox_to_anchor=(0.02, 0.89),
            ncol=3,
            handlelength=1.8,
            columnspacing=1.9,
        )
    fig.text(0.034, 0.034, note, fontsize=8, color="#41576B")
    fig.savefig(dest / (slug + ".png"), dpi=360)
    fig.savefig(dest / (slug + ".pdf"), metadata={"CreationDate": None})
    book.savefig(fig)
    plt.close(fig)


def line(ax, j, x, y, **kwargs):
    ax.plot(x, y, color=colors[j], marker=markers[j], **kwargs)


def full(m, d):
    return one(read("full/three-models", model=m + "-full", domain=d))


def dots(ax, ys, labels, xlim):
    ax.grid(False)
    ax.grid(axis="x", color="#E1E8EF")
    for i, row in enumerate(np.array(ys).T):
        ax.plot([min(row), max(row)], [i, i], lw=2, color="#B9C5D1")
    for j, y in enumerate(ys):
        line(ax, j, y, np.arange(len(labels)), linestyle="none")
    ax.set(
        xlim=xlim,
        yticks=np.arange(len(labels)),
        yticklabels=labels,
        ylim=(len(labels) - 0.45, -0.55),
    )


fig, axes = canvas(3, 3.75)
fig.subplots_adjust(left=0.15, wspace=0.20, top=0.68, bottom=0.14)
for i, (ax, k, t, lim) in enumerate(
    zip(
        axes,
        ["accuracy", "ECE10", "AUROC"],
        ["Accuracy (%)", "ECE (%)", "Correctness AUROC"],
        [(54, 101), (-1, 38), (0.64, 1)],
    )
):
    dots(
        ax,
        [
            [float(full(m, d)[k]) * (1 if i == 2 else 100) for d in domains]
            for m in models
        ],
        labels,
        lim,
    )
    ax.set_title(t)
    if i:
        ax.tick_params(labelleft=False)
    ax.axhline(4.5, color="#8796A6", lw=0.7)
finish(
    fig,
    "01-domains",
    "Fixed answers across five domains",
    "4,500 original test items. Mean gives each domain equal weight. Lower ECE indicates better calibration.",
)

fig, axes = canvas(3, 3.65)
fig.subplots_adjust(top=0.72, bottom=0.21, wspace=0.17)
for j, (m, ax) in enumerate(zip(models, axes)):
    a = sub("reliability", model=m)
    assert sum(int(r["n"]) for r in a) == 4500
    ax.plot([0, 1], [0, 1], color="#6C7C8A", ls="--", lw=1)
    x = []
    y = []
    counts = []
    for i in range(10):
        b = [r for r in a if int(r["bin"]) == i]
        if not b:
            continue
        w = [int(r["n"]) for r in b]
        x.append(np.average([float(r["mean_confidence"]) for r in b], weights=w))
        y.append(np.average([float(r["accuracy"]) for r in b], weights=w))
        counts.append(sum(w))
    ax.scatter(
        x,
        y,
        s=np.array(counts) * 0.052 + 6,
        c=colors[j],
        alpha=0.86,
        edgecolor="white",
        lw=0.4,
        zorder=3,
    )
    ax.set(
        xlim=(0.19, 1.06),
        ylim=(-0.03, 1.06),
        xticks=[0.2, 0.4, 0.6, 0.8, 1],
        xlabel="Mean confidence",
        title=names[j],
    )
    if j:
        ax.tick_params(labelleft=False)
    else:
        ax.set_ylabel("Observed accuracy")
finish(
    fig,
    "02-reliability",
    "Reliability of native probabilities",
    "Pooled test items (n = 4,500). Ten equal-width bins. Larger dots indicate more items. Dashed line indicates perfect calibration.",
    False,
)

fig, (ax,) = canvas(1, 3.9)
fig.subplots_adjust(left=0.11, right=0.94, bottom=0.20)
for j, m in enumerate(models):
    a = sub("risk", model=m, domain="macro")
    y = [float(r["risk"]) * 100 for r in a]
    assert np.isclose(y[79], float(full(m, "macro")["risk80"]) * 100)
    line(ax, j, np.arange(1, 101), y, markevery=[19, 39, 59, 79, 99])
    ax.annotate(
        f"{y[79] + 1e-10:.2f}%",
        (80, y[79]),
        xytext=(5, -10),
        textcoords="offset points",
        color=colors[j],
        fontsize=8,
    )
ax.axvline(80, lw=0.9, ls="--", color="#758699")
ax.set(
    xlabel="Coverage (%)",
    ylabel="Error among accepted answers (%)",
    xlim=(0, 102),
    ylim=(0, 27),
)
finish(
    fig,
    "03-risk",
    "Selective risk at different coverage levels",
    "Each domain is ranked separately by native confidence. Curves show mean risk across domains. Labels mark 80% coverage.",
)

fig, axes = canvas(2, 3.65)
fig.subplots_adjust(top=0.68, wspace=0.24)
for ax, k, t in zip(
    axes, ["nll", "brier"], ["Negative log-likelihood", "Multiclass Brier score"]
):
    for j, m in enumerate(models):
        vals = [float(full(m, "macro")[{"nll": "NLL", "brier": "Brier"}[k]])] + [
            np.mean([float(r[k]) for r in sub("temperature", model=m, fit=f)])
            for f in ("in_domain", "cross_domain")
        ]
        line(ax, j, range(3), vals)
    ax.set(
        xticks=range(3),
        xticklabels=["Raw", "In-domain", "Cross-domain"],
        xlim=(-0.13, 2.13),
        title=t,
    )
    ax.set_ylim(bottom=0)
finish(
    fig,
    "04-calibration",
    "Probability quality before and after temperature scaling",
    "Lower scores are better. In-domain fits use the target domain. Cross-domain fits use the other four domains. Test n = 4,500.",
)

fig, (ax,) = canvas(1, 4.5)
fig.subplots_adjust(left=0.22, right=0.90, top=0.75, bottom=0.20)
keys = [
    "native_probability",
    "entropy_confidence",
    "self_report",
    "vote_share_5",
    "vote_share_10",
    "vote_share_20",
]
for j, m in enumerate(models):
    r = one(sub("signals", model=m, domain="macro", cohort="shared"))
    assert int(r["n"]) == 684
    for i, k in enumerate(keys):
        if not r[k]:
            continue
        x = float(r[k])
        y = i + (j - 1) * 0.31
        line(ax, j, [x], [y])
        ax.text(x + 0.008, y, f"{x:.3f}", va="center", fontsize=7.5, color=colors[j])
ax.grid(False)
ax.grid(axis="x", color="#E1E8EF")
ax.set(
    yticks=range(6),
    yticklabels=[
        "Native",
        "Entropy",
        "Self-report",
        "Consistency (5)",
        "Consistency (10)",
        "Consistency (20)",
    ],
    ylim=(5.5, -0.55),
    xlim=(0.55, 0.91),
    xlabel="Correctness AUROC",
)
ax.axhline(2.5, color="#A6B2C0", lw=0.8)
finish(
    fig,
    "05-signals",
    "How well does each signal rank correct answers?",
    "Same 684 items for every signal. Jev provides native and entropy scores only. Higher AUROC indicates better ranking.",
)

fig, axes = canvas(2, 3.8)
fig.subplots_adjust(left=0.15, top=0.67, wspace=0.16, bottom=0.14)
for i, (ax, k, t, lim) in enumerate(
    zip(
        axes,
        ["agreement", "accuracy_drop"],
        ["Same answer (%)", "Accuracy loss (pp)"],
        [(59, 102), (-6, 22)],
    )
):
    ys = [
        [float(one(sub("checks", model=m, domain=d))[k]) * 100 for d in domains]
        for m in models
    ]
    lo, hi = np.min(ys), np.max(ys)
    dots(ax, ys, labels, (min(lo - 2, lim[0]), max(hi + 2, lim[1])))
    ax.set_title(t)
    ax.axhline(4.5, color="#8796A6", lw=0.7)
    if i:
        ax.tick_params(labelleft=False)
        ax.axvline(0, color="#748497", ls="--", lw=1)
finish(
    fig,
    "06-order",
    "Answer stability after reversing the options",
    "200 paired questions per domain. Loss equals original minus reversed accuracy. Negative values indicate gains after reversal.",
)


def budget(m):
    return sorted(
        read(
            "budget20/matched",
            parser="normalized",
            comparison="both",
            model=m,
            matched_through=20,
            domain="macro",
        ),
        key=lambda r: int(r["budget"]),
    )


fig, axes = canvas(2, 3.8)
fig.subplots_adjust(top=0.69, wspace=0.27, bottom=0.18)
for j, m in enumerate(models[1:], 1):
    b = budget(m)
    assert [int(r["budget"]) for r in b] == [5, 10, 20] and all(
        int(r["n"]) == 688 for r in b
    )
    for ax, k, base, factor in zip(
        axes, ["vote", "consistency"], ["fixed", "native"], [100, 1]
    ):
        line(ax, j, range(3), [float(r[k]) * factor for r in b])
        ax.axhline(float(b[0][base]) * factor, ls="--", color=colors[j], lw=1)
jev = float(
    one(read("budget20/jev-vs-vote", parser="normalized", comparison="q32_20"))[
        "jev_accuracy"
    ]
)
axes[0].axhline(jev * 100, color=colors[0], lw=1, ls="--")
for ax, t, lim in zip(
    axes, ["Vote accuracy (%)", "Consistency AUROC"], [(77, 89), (0.73, 0.87)]
):
    ax.set(
        xticks=range(3),
        xticklabels=["5", "10", "20"],
        xlabel="Samples per item",
        title=t,
        ylim=lim,
        xlim=(-0.15, 2.15),
    )
finish(
    fig,
    "07-budget",
    "Voting and error detection by sampling budget",
    "688 complete items. Dashed lines mark fixed-answer accuracy (left) and Qwen native AUROC (right). Prefixes are nested.",
)

fig, axes = canvas(2, 3.7)
fig.subplots_adjust(top=0.69, wspace=0.28, bottom=0.2)
for j, m in enumerate(models[1:], 1):
    b = budget(m)
    costs = [
        int(
            one(sub("sampling-usage", model=m, split="shared688", budget=r["budget"]))[
                "output_tokens"
            ]
        )
        / 688
        / 1000
        for r in b
    ]
    for ax, k, factor in zip(axes, ["vote", "consistency"], [100, 1]):
        vals = [float(r[k]) * factor for r in b]
        line(ax, j, costs, vals)
        for x, y, n in zip(costs, vals, [5, 10, 20]):
            ax.annotate(
                str(n),
                (x, y),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                color=colors[j],
                fontsize=8,
            )
for ax, t, lim in zip(
    axes, ["Vote accuracy (%)", "Consistency AUROC"], [(83.45, 87.5), (0.737, 0.875)]
):
    ax.set(
        title=t,
        ylim=lim,
        xlim=(0, 17),
        xlabel="Mean output tokens per item (thousands)",
    )
finish(
    fig,
    "08-tokens",
    "Performance versus generated tokens",
    "Same 688 items on both axes. Labels show samples per item. Output tokens exclude prompts and fixed-answer scoring.",
)
book.close()
