import unittest
from genopt.parameters import Parameters


class TestParameters(unittest.TestCase):

    def test_suggest_int_returns_well_structured_dict(self):
        self.assertEqual(Parameters.suggest_int(1, 10), {'type': 'int', 'low': 1, 'high': 10, 'log': False})

    def test_suggest_float_returns_well_structured_dict(self):
        self.assertEqual(Parameters.suggest_float(1, 10), {'type': 'float', 'low': 1, 'high': 10, 'log': False})
        self.assertEqual(Parameters.suggest_float(0.5, 1.5), {'type': 'float', 'low': 0.5, 'high': 1.5, 'log': False})

    def test_suggest_categorical_returns_well_structured_dict(self):
        choices = ['Hello', 'Goodbye']
        self.assertEqual(Parameters.suggest_categorical(choices), {'type': 'categorical', 'choices': choices})

    def test_low_equal_to_high_is_allowed(self):
        self.assertEqual(Parameters.suggest_int(3, 3), {'type': 'int', 'low': 3, 'high': 3, 'log': False})
        self.assertEqual(Parameters.suggest_float(3.0, 3.0), {'type': 'float', 'low': 3.0, 'high': 3.0, 'log': False})

    def test_log_scale_is_stored(self):
        self.assertEqual(Parameters.suggest_float(1e-6, 1, log=True),
                         {'type': 'float', 'low': 1e-6, 'high': 1, 'log': True})
        self.assertEqual(Parameters.suggest_int(1, 1000, log=True),
                         {'type': 'int', 'low': 1, 'high': 1000, 'log': True})

    def test_log_scale_needs_a_positive_low(self):
        for low in (0, -1, -0.5):
            with self.assertRaises(ValueError):
                Parameters.suggest_float(low, 1, log=True)
            with self.assertRaises(ValueError):
                Parameters.suggest_int(int(low), 10, log=True)

    def test_log_scale_with_low_equal_to_high_is_allowed(self):
        self.assertTrue(Parameters.suggest_int(5, 5, log=True)['log'])

    def test_suggest_int_fails_with_non_float_and_non_integer_values(self):
        for low, high in [('hi', dict()), (1, 'hi'), ('hi', 3), (list(), 'hi'), (set(), 2), (dict(), set()), (True, 3),
                          (None, 3)]:
            with self.assertRaises(ValueError):
                Parameters.suggest_int(low, high)

    def test_suggest_float_fails_with_non_float_and_non_integer_values(self):
        for low, high in [('hi', dict()), (1, 'hi'), ('hi', 3), (list(), 'hi'), (set(), 2), (dict(), set()),
                          (1.0, False), (1.0, None)]:
            with self.assertRaises(ValueError):
                Parameters.suggest_float(low, high)

    def test_low_greater_than_high_fails(self):
        with self.assertRaises(ValueError):
            Parameters.suggest_int(10, 1)
        with self.assertRaises(ValueError):
            Parameters.suggest_float(10.5, 1.5)

    def test_suggest_categorical_fails_with_non_string_values(self):
        for choices in [[1, 3, 'hi'], ['hello', 3, 'hi'], ['hello', 'hey', list()]]:
            with self.assertRaises(ValueError):
                Parameters.suggest_categorical(choices)

    def test_suggest_categorical_fails_without_choices(self):
        with self.assertRaises(ValueError):
            Parameters.suggest_categorical([])


if __name__ == '__main__':
    unittest.main()


class TestNumericBounds(unittest.TestCase):

    def test_int_bounds_must_be_integers(self):
        for low, high in [(1.5, 3), (1, 2.5)]:
            with self.assertRaises(ValueError):
                Parameters.suggest_int(low, high)

    def test_numpy_numbers_are_accepted_and_stored_as_python_numbers(self):
        import numpy as np
        space = Parameters.suggest_int(np.int64(1), np.int32(10))
        self.assertEqual(space, {'type': 'int', 'low': 1, 'high': 10, 'log': False})
        self.assertIs(type(space['low']), int)
        self.assertIs(type(Parameters.suggest_float(np.float32(0.5), 2)['high']), float)


class TestExactIntegers(unittest.TestCase):
    def test_suggest_int_rejects_bounds_beyond_float64(self):
        # Genes are stored as float64, which holds every integer up to 2**53 exactly.
        Parameters.suggest_int(-2 ** 53, 2 ** 53)
        for low, high in [(0, 2 ** 53 + 1), (-2 ** 53 - 1, 0)]:
            with self.assertRaises(ValueError):
                Parameters.suggest_int(low, high)
