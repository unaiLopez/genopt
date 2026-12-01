import unittest
from genopt.parameters import Parameters


class TestParameters(unittest.TestCase):

    def test_suggest_int_returns_well_structured_dict(self):
        self.assertEqual(Parameters.suggest_int(1, 10), {'type': 'int', 'low': 1, 'high': 10})

    def test_suggest_float_returns_well_structured_dict(self):
        self.assertEqual(Parameters.suggest_float(1, 10), {'type': 'float', 'low': 1, 'high': 10})
        self.assertEqual(Parameters.suggest_float(0.5, 1.5), {'type': 'float', 'low': 0.5, 'high': 1.5})

    def test_suggest_categorical_returns_well_structured_dict(self):
        choices = ['Hello', 'Goodbye']
        self.assertEqual(Parameters.suggest_categorical(choices), {'type': 'categorical', 'choices': choices})

    def test_low_equal_to_high_is_allowed(self):
        self.assertEqual(Parameters.suggest_int(3, 3), {'type': 'int', 'low': 3, 'high': 3})
        self.assertEqual(Parameters.suggest_float(3.0, 3.0), {'type': 'float', 'low': 3.0, 'high': 3.0})

    def test_suggest_int_fails_with_non_float_and_non_integer_values(self):
        for low, high in [('hi', dict()), (1, 'hi'), ('hi', 3), (list(), 'hi'), (set(), 2), (dict(), set()), (True, 3), (None, 3)]:
            with self.assertRaises(ValueError):
                Parameters.suggest_int(low, high)

    def test_suggest_float_fails_with_non_float_and_non_integer_values(self):
        for low, high in [('hi', dict()), (1, 'hi'), ('hi', 3), (list(), 'hi'), (set(), 2), (dict(), set()), (1.0, False), (1.0, None)]:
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
