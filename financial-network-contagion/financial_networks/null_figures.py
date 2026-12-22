from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parents[1] / "results" / "null"
d = pd.read_csv(out / "draws.csv")
s = pd.read_csv(out / "summary.csv")
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8})
fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.32), layout="constrained")
for ax, k, t in zip(
    axes,
    ["different_pct", "top_pct"],
    ["(a) Different leaders (% of dates)", "(b) Best relay reduction (%)"],
):
    row = s[(s["sample"] == "all") & (s.metric == k)].iloc[0]
    ax.hist(d["all_" + k], bins=24, color="#246678", edgecolor="white", linewidth=0.4)
    ax.axvline(row.observed, color="#b23e22", lw=1.6)
    ax.axvline(row.null_mean, color="#232339", ls="--", lw=1.1)
    ax.set_title(t, loc="left", fontsize=8, weight="bold")
    ax.set_ylabel("Panels")
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(
        row.observed,
        ax.get_ylim()[1] * 0.8,
        f"{row.observed:.2f}",
        color="#b23e22",
        ha="left" if k == "different_pct" else "right",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.2),
    )
fig.savefig(out.parents[1] / "figures" / "null.pdf")
