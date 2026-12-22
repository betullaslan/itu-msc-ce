from pathlib import Path
import numpy as np
import pandas as pd
import pywt
from financial_networks.network_construction import adjacency

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"


def networks():
    prices = pd.concat(
        [
            pd.read_csv(DATA / name, index_col=0)
            for name in ["historical_prices.csv", "extension.csv"]
        ]
    )
    x = np.log(prices.iloc[:, :12] / prices.iloc[:, :12].shift()).to_numpy()
    days = pd.read_csv(OUT / "daily.csv").query("vix>=20").reset_index(drop=True)
    graphs, weights = [], []
    for row in days.itertuples():
        t = prices.index.get_loc(row.date)
        assert prices.index[t - 1] == row.origin and prices.iat[t - 1, -1] == row.vix
        bands = pywt.swt(
            x[t - 64 : t], "db4", level=3, axis=0, norm=True, trim_approx=True
        )[:0:-1]
        u = np.array([b.var(axis=0, ddof=1).sum() for b in bands])
        weights.append(u / u.sum())
        graphs.append([adjacency(b, 0.1, 0.2) for b in bands])
    return days, prices.columns[:12].to_numpy(), np.array(graphs), np.array(weights)


def simulate(a, seed, beta, gamma, horizons):
    n = a.shape[-1]
    eye = np.eye(n)
    send = np.vstack([1 - eye, np.ones(n)])
    rates = a[:, None, :, :] * send[None, :, :, None] * beta
    i = np.broadcast_to(seed[:, None, None, None] * eye, (len(a), n + 1, n, n))
    s = 1 - i
    r = np.zeros_like(i)
    for step in range(1, max(horizons) + 1):
        new = s * (-np.expm1(-(i @ rates)))
        s = s - new
        r = r + gamma * i
        i = (1 - gamma) * i + new
        if step in horizons:
            assert min(s.min(), i.min(), r.min()) >= -1e-13
            assert np.max(abs(s + i + r - 1)) < 1e-12
            yield step, (i + r).mean(-1)


def scores(c):
    base = c[-1]
    delta = 1 - c[:-1] / base
    np.fill_diagonal(delta, 0)
    return base, 100 * delta.sum(1) / (len(base) - 1)


def run():
    OUT.mkdir(exist_ok=True)
    days, names, graphs, weights = networks()
    records = []
    for d in days.itertuples():
        a, w = graphs[d.Index], weights[d.Index]
        h = np.minimum(0.11, 0.035 * max(1, d.vix / 22) * (1 + 0.4 * w))
        beta = min(0.18, 0.1 * d.vix / 22)
        for label, seed, mult, gamma in [
            ("matched", h, 1, 0.3),
            ("slow", h, 1, 0.1),
            ("fast", h, 1, 0.6),
            ("low", h, 0.5, 0.3),
            ("high", h, 2, 0.3),
            ("unit", np.ones(3), 1, 0.3),
        ]:
            for step, out in simulate(a, seed, beta * mult, gamma, [2, 6, 12]):
                base, relay = scores(np.einsum("l,lij->ij", w, out))
                records.append(
                    [
                        d.sample,
                        d.date,
                        label,
                        step,
                        names[base.argmax()],
                        names[relay.argmax()],
                        relay.max(),
                        np.ptp(np.sort(base)[-2:]),
                        np.ptp(np.sort(relay)[-2:]),
                        *base,
                        *relay,
                    ]
                )
    df = pd.DataFrame(
        records,
        columns="sample date config steps source relay top_pct source_gap relay_gap".split()
        + ["impact_" + n for n in names]
        + ["relay_" + n for n in names],
    )
    old = pd.read_csv(OUT / "comparison_daily.csv")
    for rule, g in old.groupby("rule"):
        df = df.merge(
            g[["date", "source", "relay"]].rename(
                columns={k: k + "_" + rule for k in ("source", "relay")}
            ),
            on="date",
            validate="many_to_one",
            how="left",
        )
    assert df.notna().all().all() and len(df) == 668 * 18
    assert (df[["source_gap", "relay_gap"]] > 1e-12).all().all()
    df["different"] = df.source != df.relay
    for rule in ("state", "increment"):
        for k in ("source", "relay"):
            df[k + "_" + rule + "_same"] = df[k] == df[k + "_" + rule]
    df.to_csv(
        OUT / "sir_daily.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    allrows = pd.concat([df, df.assign(sample="all")])
    summary = (
        allrows.groupby(["sample", "config", "steps"])
        .agg(
            days=("date", "size"),
            different=("different", "sum"),
            rate=("different", "mean"),
            mean_top_pct=("top_pct", "mean"),
            **{k: (k, "sum") for k in df if k.endswith("_same")}
        )
        .reset_index()
    )
    summary.to_csv(OUT / "sir_summary.csv", index=False)
    print(
        summary.query("config=='matched' or (sample=='all' and steps==2)")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
