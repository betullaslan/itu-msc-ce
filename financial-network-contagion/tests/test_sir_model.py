import unittest
import numpy as np
from financial_networks.sir_model import simulate, scores


class Tests(unittest.TestCase):
    def run_case(self, a, b=0.3, g=0.3):
        return dict(
            simulate(np.array([a], float), np.array([1.0]), b, g, [1, 2, 6, 12])
        )

    def test_no_edges(self):
        for c in self.run_case(np.zeros((3, 3))).values():
            np.testing.assert_allclose(c, 1 / 3)

    def test_zero_beta(self):
        np.testing.assert_allclose(
            self.run_case(np.ones((3, 3)) - np.eye(3), 0)[12], 1 / 3
        )

    def test_chain(self):
        c = self.run_case([[0, 1, 0], [0, 0, 1], [0, 0, 0]], g=1)
        p = 1 - np.exp(-0.3)
        np.testing.assert_allclose(c[1][0, -1], [(1 + p) / 3, (1 + p) / 3, 1 / 3])
        self.assertAlmostEqual(c[2][0, -1, 0], (1 + p + 1 - np.exp(-0.3 * p)) / 3)
        self.assertAlmostEqual(c[2][0, 1, 0], (1 + p) / 3)
        base, relay = scores(c[2][0])
        self.assertEqual((base.argmax(), relay.argmax()), (0, 1))

    def test_reference(self):
        a = np.random.default_rng(13).random((4, 4))
        np.fill_diagonal(a, 0)
        out = self.run_case(a)
        for block in range(5):
            for seed in range(4):
                i = np.eye(4)[seed]
                s = 1 - i
                for t in range(1, 13):
                    prev = s.copy()
                    for j in range(4):
                        s[j] *= np.exp(
                            -0.3 * sum(i[k] * a[k, j] for k in range(4) if k != block)
                        )
                    i = 0.7 * i + prev - s
                    if t in out:
                        self.assertAlmostEqual(
                            out[t][0, block, seed], 1 - s.mean(), places=12
                        )


if __name__ == "__main__":
    unittest.main()
