import unittest
import numpy as np

from genopt.datatype_inference import DataTypeInference
from genopt.parameters import Parameters


class TestDataTypeInference(unittest.TestCase):
    def setUp(self):
        self.flexible_search_params = {
            'x': {'type': 'int', 'low': 1, 'high': 10},
            'y': {'type': 'categorical', 'choices': ['max_depth', 'n_estimators']},
            'z': {'type': 'float', 'low': 1, 'high': 10}
        }
        self.fixed_search_params = {
            'x': [1, 2, 3, 4],
            'y': ['max_depth', 'n_estimators'],
            'z': [1.0, 1.5, 2, 4.5, 7.2]
        }
        self.mixed_search_type_structure_params = {
            'x': [1, 2, 3, 4],
            'y': {'type': 'categorical', 'choices': ['max_depth', 'n_estimators']},
            'z': [1.0, 1.5, 2, 4.5, 7.2]
        }

    def test_infer_search_space_type_flexible_search_type(self):
        self.assertEqual(DataTypeInference.infer_search_space_type(self.flexible_search_params), 'flexible_search')

    def test_infer_search_space_type_fixed_search_type(self):
        self.assertEqual(DataTypeInference.infer_search_space_type(self.fixed_search_params), 'fixed_search')

    def test_infer_search_space_type_fixed_search_with_numpy_arrays(self):
        params = {'x': np.arange(5), 'y': [1, 2]}
        self.assertEqual(DataTypeInference.infer_search_space_type(params), 'fixed_search')

    def test_infer_search_space_type_first_param_numpy_array(self):
        params = {'x': np.arange(5), 'y': Parameters.suggest_int(1, 3)}
        with self.assertRaises(Exception):
            DataTypeInference.infer_search_space_type(params)

    def test_infer_search_space_type_with_int_keys(self):
        self.assertEqual(DataTypeInference.infer_search_space_type({0: [0, 1], 1: [0, 1]}), 'fixed_search')

    def test_infer_search_space_type_mixed_search_type_structure_params_fails(self):
        with self.assertRaises(Exception):
            DataTypeInference.infer_search_space_type(self.mixed_search_type_structure_params)

    def test_infer_search_space_type_mixed_flexible_first_fails(self):
        params = {'x': Parameters.suggest_int(1, 3), 'y': [1, 2]}
        with self.assertRaises(Exception):
            DataTypeInference.infer_search_space_type(params)

    def test_infer_search_space_type_empty_params_fails(self):
        with self.assertRaises(Exception):
            DataTypeInference.infer_search_space_type({})

    def test_infer_search_space_type_unsupported_values_fail(self):
        for params in [{'x': (1, 2)}, {'x': 3}, {'x': 'abc'}, {'x': [1, 2], 'y': None}]:
            with self.assertRaises(Exception):
                DataTypeInference.infer_search_space_type(params)

    def test_infer_search_space_type_unsupported_keys_fail(self):
        with self.assertRaises(Exception):
            DataTypeInference.infer_search_space_type({1.5: [1, 2]})

    def test_infer_search_space_type_empty_list_fails(self):
        with self.assertRaises(Exception):
            DataTypeInference.infer_search_space_type({'x': []})


if __name__ == '__main__':
    unittest.main()
