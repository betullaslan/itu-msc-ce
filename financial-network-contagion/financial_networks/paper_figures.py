from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "axes.titleweight": "bold",
    }
)
navy = "#173650"
orange = "#bb4817"
teal = "#007870"
root = Path(__file__).resolve().parents[1]
r = root / "results"


def save(name):
    plt.savefig(root / "figures" / (name + ".pdf"), bbox_inches="tight", pad_inches=0.025)
    plt.close()


fig, ax = plt.subplots(figsize=(3.4, 1.2))
ax.set(xlim=(0, 6), ylim=(-0.15, 2.06))
ax.axis("off")
for y, off in [(1.58, False), (0.46, True)]:
    ax.text(0.01, y, "Blocked" if off else "Intact", va="center", fontsize=8)
    for i, (label, color) in enumerate(zip("sij", [orange, teal, navy])):
        x = 1.9 + 1.75 * i
        ax.add_patch(
            Circle((x, y), 0.29, color=color if not (off and i == 2) else "#87979c")
        )
        ax.text(
            x,
            y,
            label,
            va="center",
            ha="center",
            color="white",
            weight="bold",
            fontsize=9,
        )
        if i == 2:
            continue
        if off and i == 1:
            ax.plot([x + 0.34, x + 1.4], [y, y], "--", color="0.6", lw=1)
            ax.text(
                x + 0.875,
                y,
                "×",
                fontsize=15,
                va="center",
                ha="center",
                color=orange,
                weight="bold",
            )
        else:
            ax.add_patch(
                FancyArrowPatch(
                    (x + 0.29, y),
                    (x + 1.46, y),
                    arrowstyle="-|>",
                    mutation_scale=10,
                    color=navy,
                    lw=1.2,
                )
            )
save("walk")
edges = pd.read_csv(root / "data" / "network_edges.csv")
labels = "AAPL MSFT JPM BAC XOM CVX JNJ PFE PG KO GLD TLT".split()
fig, axs = plt.subplots(1, 3, figsize=(7.05, 2.38), layout="constrained")
for ax, (k, g), s in zip(axs, edges.groupby("scale"), [80.36, 12.96, 6.68]):
    M = (
        g.pivot(index="source", columns="target", values="weight")
        .reindex(index=labels, columns=labels)
        .fillna(0)
    )
    im = ax.imshow(
        M,
        cmap=LinearSegmentedColormap.from_list(
            "b", ["#ffffff", "#9cceca", "#004d61", "#111f37"]
        ),
        vmin=0,
        vmax=1,
    )
    ax.set_xticks(range(12), labels, rotation=90, fontsize=6.6)
    ax.set_yticks(range(12), labels, fontsize=6.6)
    ax.tick_params(length=0, pad=2)
    ax.set_title(f"D{k}   /   {s:.2f}%   /   {len(g)} links", fontsize=8)
fig.colorbar(im, ax=axs, shrink=0.78, pad=0.015)
save("layers")
L = pd.read_csv(r / "layers.csv")
fig, axs = plt.subplots(1, 3, figsize=(7.02, 1.92), layout="constrained", sharey=True)
for ax, title, date in zip(
    axs,
    ["COVID-19", "Russia–Ukraine", "SVB"],
    ["2020-03-11", "2022-02-24", "2023-03-10"],
):
    g = L.pivot(index="origin", columns="layer", values="rho")
    t = g.index.get_loc(date)
    ax.axvspan(0, 29, color="#eff2ed")
    for k, col, ls in zip([1, 2, 3], [navy, orange, teal], ["-", "--", ":"]):
        ax.plot(
            range(-30, 60),
            g[k].iloc[t - 30 : t + 60],
            ls,
            color=col,
            lw=1.1,
            label="D" + str(k),
        )
    ax.set_xticks([-30, 0, 30, 59])
    ax.set_xlim(-30, 59)
    ax.set_title(title, fontsize=8)
    ax.grid(axis="y", alpha=0.22)
axs[0].set_ylabel("Spectral radius")
axs[2].legend(
    frameon=False,
    ncol=3,
    loc="upper center",
    fontsize=7,
    columnspacing=0.6,
    handlelength=1.5,
)
save("events")
d = pd.read_csv(r / "isolation_ranking.csv")
fig, ax = plt.subplots(figsize=(3.32, 2.33))
for m, mark, col in [(2, "o", navy), (3, "s", orange)]:
    a = (
        d[d.steps == m]
        .pivot(index="asset", columns="sample", values="mean_pct")
        .loc[labels]
    )
    for q, fill in [("archive", True), ("holdout", False)]:
        ax.plot(
            a[q],
            np.arange(12),
            ls="none",
            marker=mark,
            mfc=col if fill else "white",
            mec=col,
            ms=4,
            label=f"{m} / " + ("early" if fill else "later"),
        )
    ax.hlines(
        np.arange(12), a.archive, a.holdout, color=col, alpha=0.55, lw=0.7, zorder=0
    )
ax.set_yticks(range(12), labels, fontsize=7)
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.25)
ax.set_xlabel("Mean reduction (%)")
ax.legend(
    loc="upper left",
    bbox_to_anchor=(1.0, 1),
    borderaxespad=0,
    frameon=False,
    fontsize=7,
    handletextpad=0.15,
)
save("relay")
D = pd.read_csv(r / "daily.csv")
fig, axs = plt.subplots(1, 2, figsize=(7, 2.1), layout="constrained")
for ax, (name, g), title in zip(axs, D.groupby("sample"), ["2019–2023", "2024–2025"]):
    q = g.B95
    v = np.maximum(q, g.strength)

    def score(q):
        e = g.loss - q
        return 10000 * np.maximum(0.95 * e, -0.05 * e)

    diff = score(v) - score(q)
    x = pd.to_datetime(g.date)
    ax.step(
        x,
        diff.cumsum(),
        where="post",
        color=teal if name == "archive" else orange,
        lw=1.5,
    )
    ax.set_title(title)
    ax.axhline(0, lw=0.55, color=navy)
    ax.grid(axis="y", alpha=0.25)
    import matplotlib.dates as md

    ax.xaxis.set_major_locator(
        md.MonthLocator(bymonth=[1, 7] if name == "holdout" else [1])
    )
    ax.xaxis.set_major_formatter(
        md.DateFormatter("%b %y" if name == "holdout" else "%Y")
    )
axs[0].set_ylabel("Cumulative difference (bp)")
save("scores")
