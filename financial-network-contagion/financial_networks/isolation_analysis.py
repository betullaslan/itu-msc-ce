from pathlib import Path
import numpy as np
import pandas as pd
import pywt
from financial_networks.network_construction import adjacency

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def simulate(A, beta, h, steps):
    n = len(A)
    variants = np.repeat(A[None, :, :], n + 1, axis=0)
    variants[np.arange(n), np.arange(n), :] = 0
    S = np.broadcast_to(h * np.eye(n), variants.shape).copy()
    for _ in range(steps):
        S = np.minimum(1, S + beta * (S @ variants))
    C = S.mean(axis=2)
    delta = C[-1, :, None] - C[:-1].T
    assert delta.min() > -1e-12
    np.testing.assert_allclose(np.diag(C[:-1]), h / n, rtol=0, atol=1e-12)
    if steps == 2:
        d = A.sum(1)
        exact = h / n * beta**2 * A * d[None, :]
        np.fill_diagonal(exact, h / n * (2 * beta * d + beta**2 * (A @ d)))
        np.testing.assert_allclose(delta, exact, rtol=0, atol=1e-12)
    return C[-1], delta


def main():
    P = pd.concat(
        [
            pd.read_csv(ROOT / "data" / n, index_col=0)
            for n in ["historical_prices.csv", "extension.csv"]
        ]
    )
    names = P.columns[:12]
    X = np.log(P[names] / P[names].shift()).to_numpy()
    history = pd.read_csv(OUT / "daily.csv")
    assert history.date.is_unique
    rows = []
    day = []
    bands = []
    for row in history.query("vix>=20").itertuples():
        t = P.index.get_loc(row.date)
        assert P.index[t - 1] == row.origin and P.iat[t - 1, -1] == row.vix
        B = pywt.swt(
            X[t - 64 : t], "db4", level=3, axis=0, norm=True, trim_approx=True
        )[:0:-1]
        U = np.array([b.var(axis=0, ddof=1) for b in B])
        beta = min(0.18, 0.1 * row.vix / 22)
        W = U.sum(1) / U.sum()
        graphs = [adjacency(b, 0.1, 0.2) for b in B]
        for m in [2, 3]:
            intact = np.zeros(12)
            delta = np.zeros((12, 12))
            fixed = 0.0
            blocked = np.zeros(12)
            seeds = []
            original_strength = 0.0
            for k, (A, w, u) in enumerate(zip(graphs, W, U), 1):
                h = min(0.11, 0.035 * max(1, row.vix / 22) * (1 + 0.4 * w))
                C, D = simulate(A, beta, h, m)
                intact += w * C
                delta += w * D
                f = int(u.argmax())
                seeds.append(f)
                fixed += w * C[f]
                blocked += w * D[f]
                a = A.sum(1).argmax()
                original_strength += w * C[a]
                relay = D.copy()
                np.fill_diagonal(relay, 0)
                bands.append(
                    [
                        row.sample,
                        row.origin,
                        m,
                        k,
                        names[f],
                        names[a],
                        names[C.argmax()],
                        names[relay.sum(0).argmax()],
                    ]
                )
            if m == 2:
                np.testing.assert_allclose(
                    [fixed, original_strength],
                    [row.focus, row.strength],
                    atol=1e-10,
                    rtol=0,
                )
            ratio = delta / intact[:, None]
            all_mean = ratio.mean(0) * 100
            np.fill_diagonal(ratio, 0)
            relay = ratio.sum(0) * 100 / 11
            fixed_pct = blocked / fixed * 100
            eligible = np.ones(12, dtype=bool)
            eligible[seeds] = False
            j = np.where(eligible, fixed_pct, -np.inf).argmax()
            b = relay.argmax()
            s = intact.argmax()
            day.append(
                [
                    row.sample,
                    row.origin,
                    row.date,
                    m,
                    fixed,
                    names[j],
                    fixed_pct[j],
                    names[b],
                    relay[b],
                    names[s],
                    b == s,
                    b in seeds,
                ]
            )
            for i, name in enumerate(names):
                rows.append(
                    [
                        row.sample,
                        row.origin,
                        m,
                        name,
                        i in seeds,
                        fixed,
                        fixed - blocked[i],
                        fixed_pct[i],
                        relay[i],
                        all_mean[i],
                        intact[i],
                        i == b,
                    ]
                )
    D = pd.DataFrame(
        day,
        columns="sample origin target steps base fixed_relay fixed_drop_pct best_relay best_drop_pct best_source same relay_is_variance".split(),
    )
    R = pd.DataFrame(
        rows,
        columns="sample origin steps asset variance_source base isolated drop_pct relay_pct all_pct source_loss relay_win".split(),
    )
    L = pd.DataFrame(
        bands,
        columns="sample origin steps layer variance out_strength source relay".split(),
    )
    for file, obj in [("daily", D), ("assets", R), ("layers", L)]:
        obj.to_csv(OUT / f"isolation_{file}.csv", index=False)
    summary = D.groupby(["sample", "steps"]).agg(
        days=("origin", "size"),
        fixed_mean=("fixed_drop_pct", "mean"),
        relay_mean=("best_drop_pct", "mean"),
        same=("same", "mean"),
        variance=("relay_is_variance", "mean"),
    )
    print(summary.to_string())
    summary.to_csv(OUT / "isolation_summary.csv")
    ranking = (
        R.groupby(["sample", "steps", "asset"])
        .agg(
            mean_pct=("relay_pct", "mean"),
            wins=("relay_win", "sum"),
            all_pct=("all_pct", "mean"),
        )
        .sort_values("mean_pct", ascending=False)
    )
    ranking.to_csv(OUT / "isolation_ranking.csv")
    print(ranking.groupby(level=[0, 1]).head(3))
    print(D[D.origin == "2020-03-16"].to_string(index=False))


if __name__ == "__main__":
    main()
