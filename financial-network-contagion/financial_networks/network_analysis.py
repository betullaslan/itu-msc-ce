from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import kendalltau
from scipy.sparse.csgraph import shortest_path
import pywt

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "results"
out.mkdir(exist_ok=True)
P = pd.concat(
    [
        pd.read_csv(ROOT / "data" / n, index_col=0, parse_dates=True)
        for n in ["historical_prices.csv", "extension.csv"]
    ]
)
assert P.index.is_unique and P.index.is_monotonic_increasing and P.notna().all().all()
X = np.log(P.iloc[:, :12] / P.iloc[:, :12].shift()).to_numpy()
loss = -np.expm1(X).mean(1)
ref = pd.read_csv(ROOT / "data" / "focus_daily.csv", parse_dates=["date"])
from financial_networks.network_construction import adjacency


def metrics(A):
    mask = A > 0
    dist = shortest_path(mask.astype(float), directed=True, unweighted=True)
    np.fill_diagonal(dist, np.inf)
    return [
        mask.sum() / 132,
        A.sum() / 12,
        max(abs(np.linalg.eigvals(A))),
        (mask & mask.T).sum() / max(1, mask.sum()),
        (1 / dist).sum() / 132,
        nx.average_clustering(nx.from_numpy_array(A, create_using=nx.DiGraph)),
    ]


fields = ["density", "strength", "rho", "reciprocity", "efficiency", "clustering"]


def run(t, W=64, J=3, p=0.10, r=0.2, detail=False):
    x = X[t - W : t]
    v = P.iat[t - 1, -1]
    beta = min(0.18, 0.1 * v / 22)
    bands = pywt.swt(x, "db4", level=J, axis=0, norm=True, trim_approx=True)[:0:-1]
    U = np.array([b.var(axis=0, ddof=1) for b in bands])
    total = np.zeros(8)
    records = []
    for k, (b, w, u) in enumerate(zip(bands, U.sum(1) / U.sum(), U), 1):
        A = adjacency(b, p, r)
        d = A.sum(1)
        i = d.argmax()
        h = min(0.11, 0.035 * max(1, v / 22) * (1 + 0.4 * w))
        g = 1 + 2 * beta * d + beta**2 * A @ d
        S = h * np.eye(12)[i]
        paths = []
        for _ in range(4):
            S = np.minimum(1, S + beta * A.T @ S)
            paths.append(S.mean())
        assert abs(paths[1] - h * g[i] / 12) < 1e-12
        I = h * np.eye(12)[i]
        susceptible = 1 - I
        recovered = np.zeros(12)
        for _ in range(2):
            new = susceptible * (1 - np.exp(-beta * A.T @ I))
            recovered += 0.5 * I
            I = 0.5 * I + new
            susceptible -= new
        assert np.allclose(susceptible + I + recovered, 1)
        total += w * np.array(
            [
                *paths,
                h * g[u.argmax()] / 12,
                h * g.max() / 12,
                (1 - susceptible).mean(),
                h / 12,
            ]
        )
        if detail:
            records.append(
                [
                    P.index[t - 1],
                    P.index[t],
                    k,
                    w,
                    v,
                    loss[t],
                    P.columns[i],
                    P.columns[u.argmax()],
                    *metrics(A),
                ]
            )
    return total, records


def evaluate(group, name, T, B, C):
    for j, c in enumerate([0.95, 0.99]):
        q = np.maximum(B[:, j], C)
        e = loss[T] - q
        rows.append(
            [
                group,
                name,
                c,
                len(T),
                int((q > B[:, j]).sum()),
                int((e > 0).sum()),
                np.maximum(c * e, (c - 1) * e).mean() * 1e4,
            ]
        )


def base(T, W=64, gate=20):
    H = np.array([np.maximum(0, np.quantile(loss[t - W : t], [0.95, 0.99])) for t in T])
    v = P.iloc[T - 1, -1].to_numpy()
    return H, H * np.where(v >= gate, 1.15, 1 + v / 150)[:, None]


rows = []
layers = []
daily = []
for group, dates in [
    ("archive", ref.date.drop_duplicates().sort_values()),
    ("holdout", P.loc["2024":"2025"].index),
]:
    T = P.index.get_indexer(dates)
    v = P.iloc[T - 1, -1].to_numpy()
    H, B = base(T)
    floors = []
    for t in T:
        a, b = run(t, detail=True)
        floors.append(a)
        layers.extend(b)
    F = np.array(floors)
    evaluate(group, "historical", T, H, 0)
    evaluate(group, "VIX", T, B, 0)
    for j, label in enumerate(
        [
            "step1",
            "strength",
            "step3",
            "step4",
            "variance",
            "maximum",
            "recovery",
            "initial",
        ]
    ):
        if group == "holdout" and j in [0, 2, 3]:
            continue
        evaluate(group, label, T, B, F[:, j] * (v >= 20))
    d = pd.DataFrame(
        dict(
            date=P.index[T],
            origin=P.index[T - 1],
            vix=v,
            loss=loss[T],
            B95=B[:, 0],
            B99=B[:, 1],
            strength=F[:, 1] * (v >= 20),
            focus=F[:, 4] * (v >= 20),
            maximum=F[:, 5] * (v >= 20),
            recovery=F[:, 6] * (v >= 20),
            sample=group,
        )
    )
    daily.append(d)
    if group == "holdout":
        continue
    for col in ["B95", "B99", "strength", "focus", "maximum", "loss"]:
        np.testing.assert_allclose(
            d.set_index("date").loc[ref.date, col], ref[col], atol=1e-10, rtol=0
        )
    for gate in [15, 20, 25, 30]:
        evaluate("gate", str(gate), T, base(T, gate=gate)[1], F[:, 1] * (v >= gate))
    for key, vals in [
        ("p", [0.01, 0.05, 0.1]),
        ("r", [0.1, 0.2, 0.3, 0.4]),
        ("J", [2, 3, 4]),
        ("W", [32, 64, 128, 256]),
    ]:
        Z = T[T >= 257] if key == "W" else T
        stress = P.iloc[Z - 1, -1].values >= 20
        for val in vals:
            b = base(Z, val if key == "W" else 64)[1]
            q = np.zeros(len(Z))
            q[stress] = [run(t, **{key: val})[0][1] for t in Z[stress]]
            evaluate(key, str(val), Z, b, q)
R = pd.DataFrame(rows, columns="sample model level n changes hits score_bp".split())
R.to_csv(out / "scores.csv", index=False)
D = pd.concat(daily)
D.to_csv(out / "daily.csv", index=False)
L = pd.DataFrame(
    layers,
    columns=[
        "origin",
        "target",
        "layer",
        "weight",
        "vix",
        "loss",
        "out_node",
        "variance_node",
        *fields,
    ],
)
L.to_csv(out / "layers.csv", index=False)
events = []
for event, date in [
    ("COVID", "2020-03-11"),
    ("RU", "2022-02-24"),
    ("SVB", "2023-03-10"),
]:
    i = P.index.get_loc(date)
    for label, k in [("before", -30), ("event", 0), ("after", 30)]:
        x = L[L.origin.isin(P.index[i + k : i + k + 30])]
        assert len(x) == 90
        for layer, g in x.groupby("layer"):
            events.append([event, label, layer, *g[fields].mean()])
E = pd.DataFrame(events, columns=["event", "phase", "layer", *fields])
E.to_csv(out / "events.csv", index=False)
corr = []
for layer, g in L.groupby("layer"):
    for fld in fields:
        corr.append([layer, fld, kendalltau(g[fld], g.loss.abs()).statistic])
pd.DataFrame(corr, columns=["layer", "metric", "tau_abs_loss"]).to_csv(
    out / "kendall.csv", index=False
)
print(R.query('sample=="holdout"').to_string(index=False))
print(E.groupby(["event", "phase"])[["density", "rho"]].mean())
from financial_networks.conditional_analysis import conditional_associations

Q = conditional_associations(L, D, P.index, fields)
Q.to_csv(out / "conditional.csv", index=False)
