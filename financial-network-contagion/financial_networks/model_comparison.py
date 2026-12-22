from pathlib import Path
import pandas as pd, numpy as np, pywt
from financial_networks.network_construction import adjacency

root = Path(__file__).resolve().parents[1]
P = pd.concat(
    [
        pd.read_csv(root / "data" / n, index_col=0)
        for n in ["historical_prices.csv", "extension.csv"]
    ]
)
X = np.log(P.iloc[:, :12] / P.iloc[:, :12].shift()).to_numpy()
H = pd.read_csv(root / "results/daily.csv")
records = []
for row in H.query("vix>=20").itertuples():
    t = P.index.get_loc(row.date)
    assert P.index[t - 1] == row.origin and P.iat[t - 1, -1] == row.vix
    B = pywt.swt(X[t - 64 : t], "db4", level=3, axis=0, norm=True, trim_approx=True)[
        :0:-1
    ]
    U = np.array([b.var(axis=0, ddof=1).sum() for b in B])
    beta = min(0.18, 0.1 * row.vix / 22)
    total = np.zeros((2, 13, 12))
    floors = np.zeros(2)
    for b, w in zip(B, U / U.sum()):
        A = adjacency(b, 0.1, 0.2)
        h = min(0.11, 0.035 * max(1, row.vix / 22) * (1 + 0.4 * w))
        M = np.repeat(A[None, :, :], 13, axis=0)
        M[np.arange(12), np.arange(12)] = 0
        for j in range(2):
            s = h * np.eye(12)
            change = s
            for step in range(2):
                new = np.minimum(1, s + beta * ((s if j == 0 else change) @ M))
                change = new - s
                s = new
            C = s.mean(axis=2)
            total[j] += w * C
            d = A.sum(1)
            np.testing.assert_allclose(
                C[-1],
                h / 12 * (1 + (2 - j) * beta * d + beta**2 * (A @ d)),
                atol=1e-12,
                rtol=0,
            )
            floors[j] += w * C[-1, d.argmax()]
    assert abs(floors[0] - row.strength) < 1e-10
    reductions = total[:, 12:, :] - total[:, :12, :]
    for j in range(2):
        np.fill_diagonal(reductions[j], 0)
    np.testing.assert_allclose(reductions[0], reductions[1], rtol=0, atol=1e-12)
    for j, method in enumerate(["state", "increment"]):
        c = total[j, -1]
        r = (reductions[j] / c).sum(1) * 100 / 11
        records.append(
            [
                row.sample,
                row.date,
                method,
                floors[j],
                P.columns[c.argmax()],
                P.columns[r.argmax()],
                r.max(),
            ]
        )
D = pd.DataFrame(
    records, columns="sample date rule floor source relay relay_pct".split()
)
D.to_csv(root / "results/comparison_daily.csv", index=False)
res = []
for (sample, rule), g in D.groupby(["sample", "rule"]):
    d = H[H["sample"] == sample].set_index("date")
    C = g.set_index("date").floor.reindex(d.index, fill_value=0)
    for c, B in [(0.95, d.B95), (0.99, d.B99)]:
        q = np.maximum(B, C)
        e = d.loss - q
        res.append(
            [
                sample,
                rule,
                c,
                len(g),
                (g.source != g.relay).sum(),
                g.relay_pct.mean(),
                g.floor.mean() * 10000,
                (q > B).sum(),
                (e > 0).sum(),
                np.maximum(c * e, (c - 1) * e).mean() * 10000,
            ]
        )
R = pd.DataFrame(
    res,
    columns="sample rule level stress different mean_top_pct floor_bp raised hits score_bp".split(),
)
print(R.to_string(index=False))
R.to_csv(root / "results/comparison.csv", index=False)
for k in ["source", "relay"]:
    print(k, D.groupby("date")[k].nunique().value_counts())
