import unittest
import numpy as np

from genopt.history import QUANTILES, quantiles


class TestQuantiles(unittest.TestCase):
    def test_quantiles_equal_numpy(self):
        rng = np.random.default_rng(0)
        for rows in (1, 2, 3, 4, 7, 10, 100):
            scores = rng.normal(size=(rows, 3))
            scores[0, 1] = np.nan
            scores[-1, 2] = np.inf
            with np.errstate(invalid='ignore'):  # inf - inf, in both.
                expected = np.quantile(scores, list(QUANTILES.values()), axis=0)
                np.testing.assert_array_equal(quantiles(scores), expected)


if __name__ == '__main__':
    unittest.main()
