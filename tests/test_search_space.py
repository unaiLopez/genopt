import unittest
import numpy as np

from genopt.individual import Individual
from genopt.parameters import Parameters
from genopt.search_space import SearchSpace, decode, encode, mutate_gene, random_gene, validate_params
from genopt.utils import format_duration, random_choice, resolve_weights


class TestValidateParams(unittest.TestCase):

    def test_valid_params(self):
        validate_params({'x': [1, 2, 3], 'y': ['a', 'b'], 'z': np.arange(5), 0: [0, 1]})
        validate_params({'x': Parameters.suggest_int(1, 10), 'y': Parameters.suggest_categorical(['a']), 'z': Parameters.suggest_float(1, 2)})

    def test_invalid_params_fail(self):
        for params in [
            {}, [1, 2], {'x': (1, 2)}, {'x': 3}, {'x': 'abc'}, {'x': [1, 2], 'y': None}, {1.5: [1, 2]}, {'x': []},
            {'x': {'type': 'bool'}}, {'x': [1, 2], 'y': Parameters.suggest_int(1, 3)}, {'x': Parameters.suggest_int(1, 3), 'y': [1, 2]},
        ]:
            with self.assertRaises(ValueError, msg=str(params)):
                validate_params(params)


class TestRandomGene(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_fixed_values_keep_their_types(self):
        values = [3, 5, 'auto', None]
        genes = [random_gene(values, self.rng) for _ in range(200)]
        self.assertTrue(all(gene in values for gene in genes))
        self.assertEqual({type(gene) for gene in genes}, {int, str, type(None)})

    def test_flexible_values_are_in_range(self):
        ints = {int(random_gene(Parameters.suggest_int(-2, 2), self.rng)) for _ in range(300)}
        self.assertEqual(ints, {-2, -1, 0, 1, 2})
        self.assertTrue(all(0.5 <= random_gene(Parameters.suggest_float(0.5, 1.5), self.rng) <= 1.5 for _ in range(100)))
        choices = {random_gene(Parameters.suggest_categorical(['a', 'b']), self.rng) for _ in range(100)}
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
        for space in [Parameters.suggest_int(1, 1000, log=True), Parameters.suggest_float(1e-6, 1, log=True), Parameters.suggest_float(-2, 3)]:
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
        samples = [random_gene(space, self.rng) for _ in range(10_000)]
        self.assertTrue(all(1e-6 <= s <= 1 for s in samples))
        self.assertAlmostEqual(np.log10(np.median(samples)), -3, delta=0.15)

    def test_log_ints_favour_small_values(self):
        space = Parameters.suggest_int(1, 1000, log=True)
        samples = np.array([random_gene(space, self.rng) for _ in range(10_000)])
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
        for space, gene in [(Parameters.suggest_float(-10, 20), 3.0), (Parameters.suggest_float(1e-6, 1, log=True), 1e-3),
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
        self.assertEqual({mutate_gene(0, Parameters.suggest_int(0, 100), self.rng) for _ in range(50)} - set(range(1, 101)), set())

    def test_int_mutation_with_two_values_flips_at_the_bounds(self):
        space = Parameters.suggest_int(5, 6)
        self.assertEqual({mutate_gene(5, space, self.rng) for _ in range(50)}, {6})
        self.assertEqual({mutate_gene(6, space, self.rng) for _ in range(50)}, {5})

    def test_decode_clamped_log_floats_are_floats(self):
        self.assertIsInstance(decode(1.0, Parameters.suggest_float(1, 10, log=True)), float)
        self.assertIsInstance(decode(0.0, Parameters.suggest_float(1, 10, log=True)), float)

    def test_always_returns_a_different_value_of_the_search_space(self):
        for space, gene in [
            ([0, 1, 3, 10, -10], 3), (np.arange(5), 2), ([3, 'auto', None], 3),
            (Parameters.suggest_int(0, 10), 4), (Parameters.suggest_int(-3, -1), -3),
            (Parameters.suggest_categorical(['a', 'b', 'c', 'd']), 'a'),
        ]:
            values = list(space) if not isinstance(space, dict) else space.get('choices', range(space.get('low', 0), space.get('high', 0) + 1))
            for _ in range(100):
                new_gene = mutate_gene(gene, space, self.rng)
                self.assertNotEqual(new_gene, gene)
                self.assertIn(new_gene, list(values))

    def test_int_mutation_reaches_both_neighbours_and_never_keeps_the_gene(self):
        drawn = {mutate_gene(2, Parameters.suggest_int(0, 4), self.rng) for _ in range(300)}
        self.assertTrue({1, 3} <= drawn <= {0, 1, 3, 4})

    def test_two_values_are_flipped(self):
        self.assertEqual(mutate_gene(0, [0, 1], self.rng), 1)
        self.assertEqual(mutate_gene(1, Parameters.suggest_int(0, 1), self.rng), 0)
        self.assertEqual(mutate_gene('hello', Parameters.suggest_categorical(['hello', 'bye']), self.rng), 'bye')

    def test_single_possible_value_is_kept(self):
        self.assertEqual(mutate_gene(7, [7], self.rng), 7)
        self.assertEqual(mutate_gene(4, Parameters.suggest_int(4, 4), self.rng), 4)
        self.assertEqual(mutate_gene('only', Parameters.suggest_categorical(['only']), self.rng), 'only')

    def test_float_is_in_range(self):
        self.assertTrue(all(-10 <= mutate_gene(0.0, Parameters.suggest_float(-10, 20), self.rng) <= 20 for _ in range(100)))


class TestIndividual(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.params = {'x': [0, 1, 2, 3, 5], 'y': [11, 12, 13]}

    def test_random_individual(self):
        for _ in range(50):
            individual = Individual.random(self.params, self.rng)
            self.assertEqual(len(individual), 2)
            self.assertIn(individual.genome[0], self.params['x'])
            self.assertIn(individual.genome[1], self.params['y'])
            self.assertIsNone(individual.fitness)

    def test_as_dict(self):
        self.assertEqual(Individual(self.params, [1, 12]).as_dict(), {'x': 1, 'y': 12})


class TestUtils(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_random_choice_keeps_types(self):
        self.assertEqual({type(random_choice([3, 'auto'], self.rng)) for _ in range(100)}, {int, str})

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
    MIXED = {'x': Parameters.suggest_float(-5, 5), 'n': Parameters.suggest_int(-10, 10), 'c': Parameters.suggest_categorical(['a', 'bb'])}

    def test_to_dict_restores_python_types(self):
        genes = SearchSpace(self.MIXED).to_dict(np.array([1.5, 3.0, 1.0]))
        self.assertEqual(genes, {'x': 1.5, 'n': 3, 'c': 'bb'})
        self.assertEqual([type(value) for value in genes.values()], [float, int, str])

    def test_key_merges_negative_zero(self):
        space = SearchSpace({'x': Parameters.suggest_float(-1, 1)})
        self.assertEqual(space.key(np.array([-0.0])), space.key(np.array([0.0])))
        self.assertNotEqual(space.key(np.array([0.5])), space.key(np.array([0.0])))
        self.assertEqual(space.to_dict(np.array([-0.0])), {'x': -0.0})  # The gene keeps its sign; only the key merges.

    def test_fixed_lists_keep_types_and_duplicates(self):
        space = SearchSpace({'b': [0, False, 0.0], 'd': [1, 1, 2]})
        self.assertEqual(space.canonical, ([0, 1, 2], [0, 0, 2]))
        self.assertEqual(space.others, ([[], [], []], [[2], [2], [0, 0]]))  # 0 == False == 0.0; duplicates are kept in order.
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

    def test_random_row_matches_random_gene(self):
        for params in [{f'x{i}': Parameters.suggest_float(-5, 5) for i in range(4)},
                       {f'n{i}': Parameters.suggest_int(1, 1000, log=True) for i in range(4)},
                       {f'x{i}': Parameters.suggest_float(1e-3, 1e2, log=True) for i in range(4)},
                       {f'c{i}': Parameters.suggest_categorical(['a', 'bb', 'ccc'][:i + 1]) for i in range(3)},
                       {'b': [0, False, 0.0], 'd': [1, 1, 2], 'v': [[1], None]},
                       self.MIXED]:
            space = SearchSpace(params)
            rng_1, rng_2 = np.random.default_rng(3), np.random.default_rng(3)
            for _ in range(200):
                expected = {name: random_gene(param, rng_1) for name, param in params.items()}
                genes = space.to_dict(space.random_row(rng_2))
                self.assertEqual([(type(value), value) for value in genes.values()], [(type(value), value) for value in expected.values()], msg=str(params))
            self.assertEqual(rng_1.random(), rng_2.random())
