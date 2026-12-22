from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, kendalltau, norm


METRICS = ("density", "strength", "rho", "reciprocity", "efficiency", "clustering")


def newey_west_covariance(x, residual, session_index, maxlags=10):
    x = np.asarray(x, dtype=float)
    residual = np.asarray(residual, dtype=float)
    session_index = np.asarray(session_index)
    if (
        x.ndim != 2
        or residual.shape != (len(x),)
        or session_index.shape != (len(x),)
        or not np.issubdtype(session_index.dtype, np.integer)
        or not (np.diff(session_index) > 0).all()
        or not np.isfinite(x).all()
        or not np.isfinite(residual).all()
        or maxlags < 0
    ):
        raise ValueError("Expected finite observations on unique, ordered trading sessions.")

    scores = x * residual[:, None]
    meat = scores.T @ scores
    for lag in range(1, maxlags + 1):
        candidate = np.searchsorted(session_index, session_index + lag)
        valid = candidate < len(session_index)
        earlier = np.flatnonzero(valid)
        later = candidate[valid]
        matches = session_index[later] - session_index[earlier] == lag
        earlier, later = earlier[matches], later[matches]
        cross = scores[later].T @ scores[earlier]
        weight = 1 - lag / (maxlags + 1)
        meat += weight * (cross + cross.T)

    bread = np.linalg.inv(x.T @ x)
    cov = bread @ meat @ bread
    return (cov + cov.T) / 2


def conditional_associations(layers, daily, price_index, metrics=METRICS):
    calendar = pd.DatetimeIndex(price_index)
    if not calendar.is_unique or not calendar.is_monotonic_increasing:
        raise ValueError("The full price calendar must be unique and sorted.")

    layers = layers.copy()
    layers["target"] = pd.to_datetime(layers["target"])
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    stats = []

    for label, dates in daily.groupby("sample"):
        sample = layers[layers.target.isin(dates.date)]
        for k, g in sample.groupby("layer"):
            g = g.sort_values("target")
            session_index = calendar.get_indexer(g.target)
            if (session_index < 0).any() or not (np.diff(session_index) > 0).all():
                raise ValueError(f"Missing or duplicate trading sessions: {label}, layer {k}")

            y = g.loss.abs().to_numpy() * 10000
            for m in metrics:
                raw = g[["vix", m]]
                z = (raw - raw.mean()) / raw.std()
                x = np.column_stack((np.ones(len(z)), z.to_numpy()))
                beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
                if rank != x.shape[1] or not np.isfinite(beta).all():
                    raise ValueError(f"Invalid regression: {label}, layer {k}, {m}")
                residual = y - x @ beta
                cov = newey_west_covariance(x, residual, session_index, maxlags=10)
                var = cov[2, 2]
                if not np.isfinite(var) or var <= 0:
                    raise ValueError(f"Invalid HAC variance: {label}, layer {k}, {m}")
                p = 2 * norm.sf(abs(beta[2]) / np.sqrt(var))
                stats.append([label, k, m, kendalltau(g[m], y).statistic, beta[2], p])

    q = pd.DataFrame(stats, columns=["sample", "layer", "metric", "tau", "beta_bp", "p_HAC"])
    q["q_BH"] = q.groupby("sample").p_HAC.transform(
        lambda p: false_discovery_control(p.to_numpy(), method="bh")
    )
    return q


def main():
    root = Path(__file__).resolve().parents[1]
    price_calendar = pd.concat(
        [pd.read_csv(root / "data" / name, index_col=0, parse_dates=True)
         for name in ("historical_prices.csv", "extension.csv")]
    ).index
    layers = pd.read_csv(root / "results" / "layers.csv")
    daily = pd.read_csv(root / "results" / "daily.csv")
    q = conditional_associations(layers, daily, price_calendar)
    q.to_csv(root / "results" / "conditional.csv", index=False)
    print(q.groupby("sample").q_BH.min().to_string())


if __name__ == "__main__":
    main()
