from pathlib import Path
import numpy as np
import pandas as pd
from financial_networks.sir_model import networks, OUT
from concurrent.futures import ThreadPoolExecutor
import argparse


def destinations(rng, n):
    idx = np.arange(n)
    off = np.where(~np.eye(n, dtype=bool))[1].reshape(n, n - 1)
    p = np.tile(idx, (n, 1))
    p[idx[:, None], off] = rng.permuted(off, axis=1)
    return p


def fast(a, w, h, b, gamma=0.3):
    first = -np.expm1(-b * h * a)
    s = 1 - first - h * np.eye(a.shape[-1])
    pressure = b * ((1 - gamma) * h * a + first @ a)
    survived = s * np.exp(-pressure)
    base = h[..., 0] + first.sum(-1) + (s - survived).sum(-1)
    total = (w[..., None] * base).sum(1)
    r = np.empty_like(total)
    for k in range(a.shape[-1]):
        removed = b * first[..., k, None] * a[..., k : k + 1, :]
        change = (survived * np.expm1(removed)).sum(-1)
        r[:, k] = (
            ((w[..., None] * change).sum(1) / total).sum(-1) * 100 / (a.shape[-1] - 1)
        )
    return total / a.shape[-1], r


def inputs():
    d, n, a, w = networks()
    v = d.vix.to_numpy()[:, None]
    h = np.minimum(0.11, 0.035 * np.maximum(1, v / 22) * (1 + 0.4 * w))
    b = np.minimum(0.18, 0.1 * v / 22)
    return d, n, a, w, h[..., None, None], b[..., None, None]


def run(reps=1000, seed=5492026, workers=4):
    d, n, a, w, h, b = inputs()
    base, r = fast(a, w, h, b)
    ref = (
        pd.read_csv(OUT / "sir_daily.csv.gz")
        .query("config=='matched' and steps==2")
        .set_index("date")
        .loc[d.date]
    )
    for arr, key in [(base, "impact_"), (r, "relay_")]:
        np.testing.assert_allclose(arr, ref[[key + x for x in n]], atol=1e-11, rtol=0)
    obs = base.argmax(1) != r.argmax(1)
    assert obs.sum() == 321

    def trial(ss):
        p = destinations(np.random.default_rng(ss), len(n))
        x = a[:, :, np.arange(len(n))[:, None], p]
        if ss.spawn_key[0] == 0:
            np.testing.assert_array_equal(np.sort(x), np.sort(a))
            assert not x.diagonal(axis1=-2, axis2=-1).any()
        c, y = fast(np.ascontiguousarray(x), w, h, b)
        assert min(np.diff(np.sort(t), axis=1)[:, -1].min() for t in (c, y)) > 1e-12
        return c.argmax(1) != y.argmax(1), y.max(1)

    with ThreadPoolExecutor(workers) as pool:
        flags, top = map(
            np.array, zip(*pool.map(trial, np.random.SeedSequence(seed).spawn(reps)))
        )
    folder = OUT / "null"
    folder.mkdir(exist_ok=True)
    daily = d[["date", "sample"]].copy()
    daily["observed"] = obs
    daily["null_probability"] = flags.mean(0)
    daily["observed_top_pct"] = r.max(1)
    daily["null_top_pct"] = top.mean(0)
    daily.to_csv(folder / "daily.csv", index=False)
    sims = pd.DataFrame({"rep": np.arange(reps), "seed": seed})
    rows = []
    for group in ["all", "archive", "holdout"]:
        mask = (
            np.ones(len(d), bool)
            if group == "all"
            else (d["sample"] == group).to_numpy()
        )
        for key, actual, random in [
            ("different_pct", 100 * obs, 100 * flags),
            ("top_pct", r.max(1), top),
        ]:
            z = random[:, mask].mean(1)
            t = actual[mask].mean()
            sims[group + "_" + key] = z
            p = min(1, 2 * (1 + min((z <= t).sum(), (z >= t).sum())) / (1 + reps))
            rows.append(
                [
                    group,
                    key,
                    mask.sum(),
                    t,
                    z.mean(),
                    t - z.mean(),
                    *np.percentile(z, [2.5, 97.5]),
                    p,
                ]
            )
    sims.to_csv(folder / "draws.csv", index=False)
    result = pd.DataFrame(
        rows,
        columns="sample metric days observed null_mean diff_pp q025 q975 p_two".split(),
    )
    print(result.to_string(index=False))
    result.to_csv(folder / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
