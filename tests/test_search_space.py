import math
import unittest
import numpy as np

from genopt.individual import Individual
from genopt.mutation import Mutation
from genopt.parameters import Parameters
from genopt.search_space import MUTATION_DISTRIBUTION_INDEX, SearchSpace, polynomial_mutation, sbx, validate_params
from genopt.utils import format_duration, resolve_weights

from tests.individuals import make_individual


# One param at a time, through the arrays the optimizer uses.
def random_genes(param, count, rng) -> list:
    space = SearchSpace({'g': param})
    return [space.to_dict(codes)['g'] for codes in space.random(count, rng)]


def encode(gene, param) -> float:
    space = SearchSpace({'g': param})
    return float(space.encode(np.array([gene], dtype=float), space.numeric_columns)[0])


def decode(unit: float, param):
    space = SearchSpace({'g': param})
    return space.to_dict(space.decode(np.array([unit]), space.numeric_columns))['g']


def mutate_gene(gene, param, rng):
    space = SearchSpace({'g': param})
    codes, _ = Mutation('single-gene', 1.0, space).mutate(np.array([[gene]], dtype=float), rng)
    return space.to_dict(codes[0])['g']


class TestValidateParams(unittest.TestCase):

    def test_valid_params(self):
        validate_params({'x': [1, 2, 3], 'y': ['a', 'b'], 'z': np.arange(5), 0: [0, 1]})
        validate_params({'x': Parameters.suggest_int(1, 10), 'y': Parameters.suggest_categorical(['a']),
                         'z': Parameters.suggest_float(1, 2)})

    def test_invalid_params_fail(self):
        for params in [
            {}, [1, 2], {'x': (1, 2)}, {'x': 3}, {'x': 'abc'}, {'x': [1, 2], 'y': None}, {1.5: [1, 2]}, {'x': []},
            {'x': {'type': 'bool'}},
            {'x': [1, 2], 'y': Parameters.suggest_int(1, 3)},
            {'x': Parameters.suggest_int(1, 3), 'y': [1, 2]},
        ]:
            with self.assertRaises(ValueError, msg=str(params)):
                validate_params(params)


class TestRandomGenes(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_fixed_values_keep_their_types(self):
        values = [3, 5, 'auto', None]
        genes = random_genes(values, 200, self.rng)
        self.assertTrue(all(gene in values for gene in genes))
        self.assertEqual({type(gene) for gene in genes}, {int, str, type(None)})

    def test_flexible_values_are_in_range(self):
        ints = set(random_genes(Parameters.suggest_int(-2, 2), 300, self.rng))
        self.assertEqual(ints, {-2, -1, 0, 1, 2})
        values = random_genes(Parameters.suggest_float(0.5, 1.5), 100, self.rng)
        self.assertTrue(all(0.5 <= value <= 1.5 for value in values))
        choices = set(random_genes(Parameters.suggest_categorical(['a', 'b']), 100, self.rng))
        self.assertEqual(choices, {'a', 'b'})


class TestEncodeDecode(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_every_int_survives_a_round_trip(self):
        for log in (False, True):
            for low, high in [(0, 9), (-3, 4), (1, 1000), (5, 5), (1, 2)]:
                if log and low <= 0:
                    continue
                space = Parameters.suggest_int(low, high, log=log)
                for value in range(low, high + 1):
                    with self.subTest(space=space, value=value):
                        self.assertEqual(decode(encode(value, space), space), value)

    def test_encoding_is_in_the_unit_interval(self):
        for space in [Parameters.suggest_int(1, 1000, log=True), Parameters.suggest_float(1e-6, 1, log=True),
                      Parameters.suggest_float(-2, 3)]:
            for unit in (0.0, 0.3, 0.999999, 1.0):
                self.assertTrue(space['low'] <= decode(unit, space) <= space['high'])

    def test_floats_survive_a_round_trip(self):
        for log, low, high in [(False, -5.0, 10.0), (True, 1e-6, 1.0), (True, 1e-8, 0.1)]:
            space = Parameters.suggest_float(low, high, log=log)
            for value in self.rng.uniform(low, high, 100):
                self.assertAlmostEqual(decode(encode(value, space), space) / value, 1.0, places=9)

    def test_int_intervals_have_equal_width(self):
        space = Parameters.suggest_int(0, 3)
        self.assertEqual([decode(u, space) for u in (0.0, 0.24, 0.26, 0.5, 0.74, 0.76, 1.0)], [0, 0, 1, 2, 2, 3, 3])

    def test_log_floats_are_uniform_in_log_space(self):
        space = Parameters.suggest_float(1e-6, 1, log=True)
        samples = random_genes(space, 10_000, self.rng)
        self.assertTrue(all(1e-6 <= s <= 1 for s in samples))
        self.assertAlmostEqual(np.log10(np.median(samples)), -3, delta=0.15)

    def test_log_ints_favour_small_values(self):
        space = Parameters.suggest_int(1, 1000, log=True)
        samples = np.array(random_genes(space, 10_000, self.rng))
        self.assertTrue(1 <= samples.min() and samples.max() <= 1000)
        self.assertAlmostEqual(np.mean(samples <= 31), 0.5, delta=0.05)

    def test_log_mutation_stays_in_range_and_changes_ints(self):
        space = Parameters.suggest_int(1, 20, log=True)
        for _ in range(200):
            self.assertNotEqual(mutate_gene(3, space, self.rng), 3)
        self.assertEqual(mutate_gene(7, Parameters.suggest_int(7, 7, log=True), self.rng), 7)
        floats = [mutate_gene(0.5, Parameters.suggest_float(1e-6, 1, log=True), self.rng) for _ in range(200)]
        self.assertTrue(all(1e-6 <= f <= 1 for f in floats))


class TestMutateGene(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_float_mutation_is_a_small_step_inside_the_bounds(self):
        for space, gene in [(Parameters.suggest_float(-10, 20), 3.0),
                            (Parameters.suggest_float(1e-6, 1, log=True), 1e-3),
                            (Parameters.suggest_float(0, 1), 0.0), (Parameters.suggest_float(0, 1), 1.0)]:
            new_genes = np.array([mutate_gene(gene, space, self.rng) for _ in range(1000)])
            self.assertTrue(np.all((space['low'] <= new_genes) & (new_genes <= space['high'])))
            steps = np.abs(np.array([encode(g, space) for g in new_genes]) - encode(gene, space))
            self.assertLess(np.median(steps), 0.1)

    def test_int_mutation_moves_to_a_neighbour_when_the_step_is_too_small(self):
        space = Parameters.suggest_int(0, 100)
        new_genes = [mutate_gene(50, space, self.rng) for _ in range(500)]
        self.assertTrue(all(type(g) is int and g != 50 and 0 <= g <= 100 for g in new_genes))
        self.assertTrue(sum(abs(g - 50) == 1 for g in new_genes) > 100)
        values = {mutate_gene(0, Parameters.suggest_int(0, 100), self.rng) for _ in range(50)}
        self.assertLessEqual(values, set(range(1, 101)))

    def test_int_mutation_with_two_values_flips_at_the_bounds(self):
        space = Parameters.suggest_int(5, 6)
        self.assertEqual({mutate_gene(5, space, self.rng) for _ in range(50)}, {6})
        self.assertEqual({mutate_gene(6, space, self.rng) for _ in range(50)}, {5})

    def test_decode_clamped_log_floats_are_floats(self):
        self.assertIsInstance(decode(1.0, Parameters.suggest_float(1, 10, log=True)), float)
        self.assertIsInstance(decode(0.0, Parameters.suggest_float(1, 10, log=True)), float)

    def test_always_returns_a_different_value_of_the_search_space(self):
        for space, gene in [(Parameters.suggest_int(0, 10), 4), (Parameters.suggest_int(-3, -1), -3)]:
            for _ in range(100):
                new_gene = mutate_gene(gene, space, self.rng)
                self.assertNotEqual(new_gene, gene)
                self.assertIn(new_gene, range(space['low'], space['high'] + 1))

    def test_int_mutation_reaches_both_neighbours_and_never_keeps_the_gene(self):
        drawn = {mutate_gene(2, Parameters.suggest_int(0, 4), self.rng) for _ in range(300)}
        self.assertTrue({1, 3} <= drawn <= {0, 1, 3, 4})

    def test_two_values_are_flipped(self):
        self.assertEqual(mutate_gene(1, Parameters.suggest_int(0, 1), self.rng), 0)

    def test_single_possible_value_is_kept(self):
        self.assertEqual(mutate_gene(4, Parameters.suggest_int(4, 4), self.rng), 4)

    def test_float_is_in_range(self):
        values = [mutate_gene(0.0, Parameters.suggest_float(-10, 20), self.rng) for _ in range(100)]
        self.assertTrue(all(-10 <= value <= 20 for value in values))


class TestIndividual(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.params = {'x': [0, 1, 2, 3, 5], 'y': [11, 12, 13]}

    def test_random_genomes(self):
        space = SearchSpace(self.params)
        for codes in space.random(50, self.rng):
            x, y = space.to_dict(codes).values()
            self.assertIn(x, self.params['x'])
            self.assertIn(y, self.params['y'])

    def test_as_dict(self):
        self.assertEqual(make_individual(self.params, [1, 12]).as_dict(), {'x': 1, 'y': 12})


class TestUtils(unittest.TestCase):
    def test_resolve_weights(self):
        self.assertEqual(resolve_weights(None, 2), [0.5, 0.5])
        self.assertEqual(resolve_weights([0.7, 0.2, 0.1], 3), [0.7, 0.2, 0.1])
        self.assertEqual(resolve_weights(np.array([0.5, 0.5]), 2), [0.5, 0.5])
        self.assertEqual(resolve_weights([1.0, 0.0], 2), [1.0, 0.0])

    def test_invalid_weights_fail(self):
        for weights, number_of_objectives in [([0.5, 0.6], 2), ([1.0], 2), ([1.5, -0.5], 2)]:
            with self.assertRaises(ValueError):
                resolve_weights(weights, number_of_objectives)

    def test_format_duration(self):
        self.assertEqual(format_duration(10), '0 hours 00 minutes 10 seconds')
        self.assertEqual(format_duration(125.5), '0 hours 02 minutes 05.500000 seconds')
        self.assertEqual(format_duration(26 * 3600 + 3 * 60 + 4), '26 hours 03 minutes 04 seconds')


if __name__ == '__main__':
    unittest.main()


class TestSearchSpace(unittest.TestCase):
    MIXED = {'x': Parameters.suggest_float(-5, 5), 'n': Parameters.suggest_int(-10, 10),
             'c': Parameters.suggest_categorical(['a', 'bb'])}

    def test_to_dict_restores_python_types(self):
        genes = SearchSpace(self.MIXED).to_dict(np.array([1.5, 3.0, 1.0]))
        self.assertEqual(genes, {'x': 1.5, 'n': 3, 'c': 'bb'})
        self.assertEqual([type(value) for value in genes.values()], [float, int, str])

    def test_key_merges_negative_zero(self):
        space = SearchSpace({'x': Parameters.suggest_float(-1, 1)})
        zero, negative_zero, half = (Individual(space, np.array([value])) for value in (0.0, -0.0, 0.5))
        self.assertEqual(negative_zero.key, zero.key)
        self.assertNotEqual(half.key, zero.key)

    def test_fixed_lists_keep_types_and_duplicates(self):
        space = SearchSpace({'b': [0, False, 0.0], 'd': [1, 1, 2]})
        self.assertEqual(space.canonical, ([0, 1, 2], [0, 0, 2]))
        self.assertEqual([space.other_codes(0, code) for code in (0.0, 1.0, 2.0)], [[], [], []])  # 0 == False == 0.0.
        # Duplicates are kept in order.
        self.assertEqual([space.other_codes(1, code) for code in (0.0, 2.0)], [[2], [0, 0]])
        genes = space.to_dict(np.array([1.0, 2.0]))
        self.assertIs(genes['b'], False)
        self.assertEqual(genes['d'], 2)

    def test_to_dict_returns_original_objects(self):
        values = [[1, 2], {'a': 1}, None]
        space = SearchSpace({'v': values})
        for index, value in enumerate(values):
            self.assertIs(space.to_dict(np.array([float(index)]))['v'], value)

    def test_numpy_fixed_lists_give_numpy_values(self):
        values = np.arange(-3, 4)
        gene = SearchSpace({'v': values}).to_dict(np.array([2.0]))['v']
        self.assertEqual(gene, -1)
        self.assertIsInstance(gene, np.int64)



SAMPLES = 100_000
NUMERIC = {'n': Parameters.suggest_int(-2, 2), 'm': Parameters.suggest_int(1, 1000, log=True),
           'x': Parameters.suggest_float(-5, 5), 'y': Parameters.suggest_float(1e-3, 1e2, log=True),
           'p': Parameters.suggest_int(7, 7), 'q': Parameters.suggest_float(3, 3, log=True)}


class TestVectorizedKernels(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_decode_inverts_encode(self):
        space = SearchSpace({**NUMERIC, 'c': Parameters.suggest_categorical(['a', 'bb', 'ccc'])})
        codes = space.random(SAMPLES, self.rng)
        columns = space.numeric_columns
        units = space.encode(codes[:, columns], columns)
        self.assertTrue(((units >= 0) & (units <= 1)).all())
        decoded = space.decode(units, columns)
        ints = space.kinds[columns] == 1
        np.testing.assert_array_equal(decoded[:, ints], codes[:, columns][:, ints])
        np.testing.assert_allclose(decoded[:, ~ints], codes[:, columns][:, ~ints], rtol=1e-12, atol=0)
        # Element by element: any shape, one column per value.
        flat = np.tile(columns, 3)
        np.testing.assert_array_equal(space.encode(codes[:3, columns].ravel(), flat), units[:3].ravel())

    def test_random_stays_in_bounds_and_is_uniform(self):
        space = SearchSpace({**NUMERIC, 'c': Parameters.suggest_categorical(['a', 'bb', 'ccc'])})
        codes = space.random(SAMPLES, self.rng)
        self.assertTrue(((codes[:, :6] >= space.low[:6]) & (codes[:, :6] <= space.high[:6])).all())
        for column, values in [(0, range(-2, 3)), (6, range(3))]:
            frequencies = np.array([np.mean(codes[:, column] == value) for value in values])
            np.testing.assert_allclose(frequencies, 1 / len(values), atol=0.01)
        np.testing.assert_array_equal(codes[:, [0, 1, 4]], np.floor(codes[:, [0, 1, 4]]))

    def test_random_gives_equal_list_values_one_code(self):
        space = SearchSpace({'b': [0, False, 0, 0.0], 'd': [1, 1, 2]})
        codes = space.random(SAMPLES, self.rng)
        self.assertEqual(set(codes[:, 0]), {0.0, 1.0, 3.0})
        np.testing.assert_allclose(np.mean(codes[:, 1] == 0), 2 / 3, atol=0.01)

    def test_sbx_keeps_the_mean(self):
        units_1 = self.rng.random(SAMPLES)
        units_2 = self.rng.random(SAMPLES)
        child_1, child_2 = sbx(np.stack([units_1, units_2]), self.rng)
        self.assertTrue(((child_1 >= 0) & (child_1 <= 1) & (child_2 >= 0) & (child_2 <= 1)).all())
        inside = (child_1 > 0) & (child_1 < 1) & (child_2 > 0) & (child_2 < 1)
        self.assertGreater(inside.mean(), 0.9)
        np.testing.assert_allclose((child_1 + child_2)[inside] / 2, (units_1 + units_2)[inside] / 2, rtol=0, atol=1e-12)

    def test_polynomial_mutation_stays_in_the_unit_interval_with_the_expected_steps(self):
        units = self.rng.random(SAMPLES)
        mutated = polynomial_mutation(units, self.rng)
        self.assertTrue(((mutated >= 0) & (mutated <= 1)).all())
        # Far from the bounds, |step| = 1 - (2 r) ** (1 / (eta + 1)) with r uniform in [0, 0.5): its median is at
        # 2 r = 0.5.
        steps = np.abs(polynomial_mutation(np.full(SAMPLES, 0.5), self.rng) - 0.5)
        expected = 1 - 0.5 ** (1 / (MUTATION_DISTRIBUTION_INDEX + 1))
        self.assertAlmostEqual(np.median(steps) / expected, 1, delta=0.01)

    def test_kernels_give_the_same_bits_as_plain_python(self):
        # NumPy's log, exp and power depend on its version and on the CPU, so no kernel may use them.
        params = {'m': Parameters.suggest_int(1, 1000, log=True), 'y': Parameters.suggest_float(1e-3, 1e2, log=True)}
        space = SearchSpace(params)
        columns = np.array([0, 1])
        codes = space.random(2000, self.rng)
        units = space.encode(codes, columns)
        logs = [((math.log(m) + math.log(m + 1)) / 2, math.log(y)) for m, y in codes.tolist()]
        spans = [(0.0, math.log(1001)), (math.log(1e-3), math.log(1e2))]
        expected = []
        for row in logs:
            expected.append([(log - start) / (end - start) for log, (start, end) in zip(row, spans)])
        self.assertEqual(units.tolist(), expected)

        expected = []
        for row in units.tolist():
            log_m, log_y = [start + unit * (end - start) for unit, (start, end) in zip(row, spans)]
            m = math.floor(math.exp(log_m))
            y = math.exp(log_y)
            expected.append([min(max(m, 1), 1000), min(max(y, 1e-3), 1e2)])
        self.assertEqual(space.decode(units, columns).tolist(), expected)

        points = self.rng.random(2000)
        r = np.random.default_rng(1).random(2000).tolist()
        expected = []
        for u, x in zip(points.tolist(), r):
            beta = 2 * x if x <= 0.5 else 1 / (2 * (1 - x))
            for _ in range(4):  # The 16th root.
                beta = math.sqrt(beta)
            child = 0.5 * ((1 + beta) * u + (1 - beta) * 0.3)
            expected.append(min(max(child, 0.0), 1.0))
        parents = np.stack([points, np.full(2000, 0.3)])
        first_children, _ = sbx(parents, np.random.default_rng(1))
        self.assertEqual(first_children.tolist(), expected)

        expected = []
        for u, x in zip(points.tolist(), r):
            if x < 0.5:
                step = (2 * x + (1 - 2 * x) * (1 - u) ** 21) ** (1 / 21) - 1
            else:
                step = 1 - (2 * (1 - x) + 2 * (x - 0.5) * u ** 21) ** (1 / 21)
            expected.append(min(max(u + step, 0.0), 1.0))
        self.assertEqual(polynomial_mutation(points, np.random.default_rng(1)).tolist(), expected)
