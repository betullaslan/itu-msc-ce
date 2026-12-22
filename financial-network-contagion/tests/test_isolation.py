import numpy as np
from financial_networks.isolation_analysis import simulate

A = np.array([[0.0, 1, 0], [0, 0, 1], [0, 0, 0]])
for m in (2, 3):
    c, d = simulate(A, 0.1, 0.09, m)
    assert d[0, 1] > 0 and np.allclose(d[:, 2], 0)
    assert np.allclose(simulate(0 * A, 0.1, 0.09, m)[1], 0)
    P = [2, 0, 1]
    np.testing.assert_allclose(
        simulate(A[np.ix_(P, P)], 0.1, 0.09, m)[1], d[np.ix_(P, P)]
    )
    for seed in range(3):
        for j in range(3):
            B = A.copy()
            B[j] = 0
            s = np.eye(3)[seed] * 0.09
            for _ in range(m):
                s = np.minimum(1, s + 0.1 * B.T @ s)
            assert abs(c[seed] - d[seed, j] - s.mean()) < 1e-13
assert abs(simulate(A, 0.1, 0.09, 2)[1][0, 1] - 0.0003) < 1e-13
print("PASS: chain, sink, empty graph, relabeling, explicit updates and closed form")
