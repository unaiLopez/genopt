import unittest
import numpy as np
import pandas as pd

from genopt.utils import normalize_best_score_by_index, rename_best_score_name_by_index, calculate_weighted_sum_score_by_index, define_weights_by_default_if_not_defined


class TestUtils(unittest.TestCase):

    def test_normalize_maximize(self):
        df = normalize_best_score_by_index(pd.DataFrame({'best_score_0': [0, 5, 10]}), ['maximize'], 0)
        self.assertEqual(df['normalized_best_score_0'].tolist(), [0.0, 0.5, 1.0])

    def test_normalize_minimize(self):
        df = normalize_best_score_by_index(pd.DataFrame({'best_score_0': [0, 5, 10]}), ['minimize'], 0)
        self.assertEqual(df['normalized_best_score_0'].tolist(), [1.0, 0.5, 0.0])

    def test_normalize_constant_scores_does_not_produce_nan(self):
        for direction in ['minimize', 'maximize']:
            df = normalize_best_score_by_index(pd.DataFrame({'best_score_0': [3, 3, 3]}), [direction], 0)
            self.assertFalse(df['normalized_best_score_0'].isna().any())

    def test_normalize_unknown_direction_fails(self):
        with self.assertRaises(Exception):
            normalize_best_score_by_index(pd.DataFrame({'best_score_0': [0, 1]}), ['unknown'], 0)

    def test_rename_best_score_name_by_index(self):
        df = pd.DataFrame({'best_score_0': [1], 'best_score_1': [2]})
        df = rename_best_score_name_by_index(df, ['a', 'b'], 1)
        self.assertEqual(list(df.columns), ['best_score_0', 'b'])
        df = rename_best_score_name_by_index(df, None, 0)
        self.assertEqual(list(df.columns), ['best_score_0', 'b'])

    def test_calculate_weighted_sum_score_by_index(self):
        df = pd.DataFrame({'normalized_best_score_0': [1.0, 0.0], 'normalized_best_score_1': [0.0, 1.0]})
        df = calculate_weighted_sum_score_by_index(df, [0.25, 0.75], 0)
        df = calculate_weighted_sum_score_by_index(df, [0.25, 0.75], 1)
        self.assertEqual(df['overall_best_score'].tolist(), [0.25, 0.75])

    def test_define_weights_by_default(self):
        self.assertEqual(define_weights_by_default_if_not_defined(None, ['minimize', 'maximize']), [0.5, 0.5])

    def test_define_weights_accepts_float_rounding(self):
        self.assertEqual(define_weights_by_default_if_not_defined([0.7, 0.2, 0.1], ['minimize'] * 3), [0.7, 0.2, 0.1])
        self.assertEqual(define_weights_by_default_if_not_defined(np.array([0.5, 0.5]), ['minimize'] * 2), [0.5, 0.5])

    def test_define_weights_not_summing_one_fails(self):
        with self.assertRaises(Exception):
            define_weights_by_default_if_not_defined([0.5, 0.6], ['minimize'] * 2)

    def test_define_weights_with_wrong_length_fails(self):
        with self.assertRaises(Exception):
            define_weights_by_default_if_not_defined([1.0], ['minimize'] * 2)


if __name__ == '__main__':
    unittest.main()
