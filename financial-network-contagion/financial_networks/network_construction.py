from functools import lru_cache
import numpy as np
from scipy.stats import f


@lru_cache(None)
def cut(df, p):
    return f.isf(p, 1, df)


def adjacency(b, p, r):
    c = np.corrcoef(np.c_[b[:-1], b[1:]].T)
    R = c[:12, 12:]
    a = c[:12, :12]
    z = R.diagonal()
    den = (1 - a * a) * (1 - z * z)
    np.fill_diagonal(den, 1)
    assert den.min() > 0
    u = (R - a * z) ** 2 / den
    np.fill_diagonal(u, 0)
    df = len(b) - 4
    F = df * u / (1 - u)
    A = np.where(F > cut(df, p), np.log1p(F), np.where(abs(R) > r, abs(R), 0))
    np.fill_diagonal(A, 0)
    return A / A.max() if A.max() > 0 else A
