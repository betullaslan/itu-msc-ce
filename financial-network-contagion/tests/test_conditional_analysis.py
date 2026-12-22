import unittest

import numpy as np

from financial_networks.conditional_analysis import newey_west_covariance


class TestCalendarHAC(unittest.TestCase):
    def setUp(self):
        self.x = np.column_stack((np.ones(6), [-2., 1., 0., 3., 2., -1.]))
        self.y = np.array([1., 4., 2., 6., 4., 3.])
        beta = np.linalg.lstsq(self.x, self.y, rcond=None)[0]
        self.e = self.y - self.x @ beta

    def reference(self, sessions, lag):
        scores = self.x * self.e[:, None]
        dist = np.abs(sessions[:, None] - sessions[None, :])
        kernel = np.maximum(0, 1 - dist / (lag + 1))
        bread = np.linalg.inv(self.x.T @ self.x)
        return bread @ (scores.T @ kernel @ scores) @ bread

    def test_contiguous_and_gapped_calendar(self):
        for sessions in (np.arange(6), np.array([0, 1, 4, 45, 46, 48])):
            for lag in (0, 1, 3, 10):
                with self.subTest(sessions=sessions, lag=lag):
                    np.testing.assert_allclose(
                        newey_west_covariance(self.x, self.e, sessions, lag),
                        self.reference(sessions, lag),
                        rtol=1e-12, atol=1e-12,
                    )

    def test_gap_not_treated_as_one_lag(self):
        gap = np.array([0, 1, 2, 47, 48, 49])
        self.assertFalse(np.allclose(
            newey_west_covariance(self.x, self.e, gap, 10),
            newey_west_covariance(self.x, self.e, np.arange(6), 10),
        ))

    def test_no_pairs_past_lag_limit(self):
        gap = np.arange(6) * 20
        np.testing.assert_allclose(
            newey_west_covariance(self.x, self.e, gap, 10),
            newey_west_covariance(self.x, self.e, gap, 0),
        )


if __name__ == "__main__":
    unittest.main()
