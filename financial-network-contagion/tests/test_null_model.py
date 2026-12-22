import unittest
import numpy as np
from financial_networks.null_model import fast, destinations
from financial_networks.sir_model import simulate, scores


class NullTests(unittest.TestCase):
    def test_permutations(self):
        rng = np.random.default_rng(4)
        a = rng.random((3, 3, 12, 12))
        a[a < 0.55] = 0
        idx = np.arange(12)
        a[..., idx, idx] = 0
        for _ in range(50):
            p = destinations(rng, 12)
            x = a[..., idx[:, None], p]
            np.testing.assert_array_equal(np.sort(x), np.sort(a))
            np.testing.assert_allclose(x.sum(-1), a.sum(-1))
            self.assertFalse(x[..., idx, idx].any())
            np.testing.assert_array_equal(np.sort(p), np.tile(idx, (12, 1)))

    def test_full_simulation(self):
        rng = np.random.default_rng(1234)
        for size in [3, 12]:
            for _ in range(12):
                a = rng.random((3, size, size))
                a[a < 0.6] = 0
                idx = np.arange(size)
                a[:, idx, idx] = 0
                a = a[:, idx[:, None], destinations(rng, size)]
                h = rng.uniform(0.03, 0.11, 3)
                w = rng.dirichlet(np.ones(3))
                b = rng.uniform(0.09, 0.18)
                ref = scores(
                    np.einsum("l,lij->ij", w, dict(simulate(a, h, b, 0.3, [2]))[2])
                )
                out = fast(a[None], w[None], h[None, :, None, None], b)
                for x, y in zip(ref, out):
                    np.testing.assert_allclose(x, y[0], atol=1e-11, rtol=0)
