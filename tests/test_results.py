import unittest
import pandas as pd

from genopt.individual import Individual
from genopt.results import Results


def make_individual(genome, fitness):
    individual = Individual({'x': None, 'y': None}, 'fixed_search', None)
    individual.genome = genome
    individual.fitness = fitness
    return individual


class TestResults(unittest.TestCase):
    def setUp(self):
        self.results = Results()

    def _add_single_objective_generations(self):
        for generation, score in enumerate([5, 3, 9, 1]):
            self.results.add_generation_results(generation, score, {'x': generation, 'y': -generation})

    def _add_multiple_objective_generations(self):
        # (minimize, maximize). Generation 2 is the best on both objectives.
        for generation, score in enumerate([(5, 1), (3, 2), (1, 10), (4, 4)]):
            self.results.add_generation_results(generation, score, {'x': generation, 'y': -generation})

    def test_get_best_score(self):
        self.assertEqual(self.results.best_score, None)

    def test_set_best_score(self):
        self.results.best_score = 100
        self.assertEqual(self.results.best_score, 100)

    def test_get_best_individual(self):
        self.assertEqual(self.results.best_individual, None)

    def test_set_best_individual(self):
        best_individual = {'x': 100, 'y': 3}
        self.results.best_individual = best_individual
        self.assertEqual(self.results.best_individual, best_individual)

    def test_get_execution_time(self):
        self.assertEqual(self.results.execution_time, None)

    def test_set_execution_time(self):
        self.results.execution_time = 10
        self.assertEqual(self.results.execution_time, '0 hours 00 minutes 10 seconds')

    def test_set_execution_time_with_fractions_and_minutes(self):
        self.results.execution_time = 125.5
        self.assertEqual(self.results.execution_time, '0 hours 02 minutes 05.500000 seconds')

    def test_set_execution_time_longer_than_a_day(self):
        self.results.execution_time = 26 * 3600 + 3 * 60 + 4
        self.assertEqual(self.results.execution_time, '26 hours 03 minutes 04 seconds')

    def test_best_per_generation_dataframe(self):
        self.assertTrue(isinstance(self.results.best_per_generation_dataframe, pd.DataFrame))

    def test_set_best_per_generation_dataframe(self):
        new_best_per_generation_dataframe = pd.DataFrame({'generation': [1], 'best_score': [10], 'x': [2], 'y': [1]})
        self.results.best_per_generation_dataframe = new_best_per_generation_dataframe
        self.assertEqual(len(self.results.best_per_generation_dataframe), 1)

    def test_add_generation_results(self):
        self.results.add_generation_results(1, 10, {'x': 5, 'y': 5})
        df = self.results.best_per_generation_dataframe
        self.assertEqual(len(df), 1)
        self.assertEqual(list(df.columns), ['generation', 'best_score', 'x', 'y'])
        self.assertEqual(df.iloc[0].tolist(), [1, 10, 5, 5])

    def test_add_generation_results_keeps_a_unique_index(self):
        self._add_single_objective_generations()
        self.assertEqual(list(self.results.best_per_generation_dataframe.index), [0, 1, 2, 3])

    def test_add_generation_results_with_multiple_objectives(self):
        self._add_multiple_objective_generations()
        self.assertEqual(self.results.best_per_generation_dataframe['best_score'].tolist(), [(5, 1), (3, 2), (1, 10), (4, 4)])

    def test_sort_best_per_generation_dataframe_not_supported_direction_fails(self):
        self._add_single_objective_generations()
        with self.assertRaises(Exception):
            self.results.sort_best_per_generation_dataframe('unknown')
        with self.assertRaises(Exception):
            self.results.sort_best_per_generation_dataframe(3)

    def test_sort_best_per_generation_dataframe_minimize(self):
        self._add_single_objective_generations()
        self.results.sort_best_per_generation_dataframe('minimize')
        self.assertEqual(self.results.best_per_generation_dataframe['best_score'].tolist(), [1, 3, 5, 9])

    def test_sort_best_per_generation_dataframe_maximize(self):
        self._add_single_objective_generations()
        self.results.sort_best_per_generation_dataframe('maximize')
        self.assertEqual(self.results.best_per_generation_dataframe['best_score'].tolist(), [9, 5, 3, 1])

    def test_sort_best_per_generation_dataframe_with_score_name(self):
        self._add_single_objective_generations()
        self.results.sort_best_per_generation_dataframe('minimize', score_names='loss')
        self.assertEqual(self.results.best_per_generation_dataframe['loss'].tolist(), [1, 3, 5, 9])
        self.assertNotIn('best_score', self.results.best_per_generation_dataframe.columns)

    def test_sort_best_per_generation_dataframe_single_objective_with_list_score_names_fails(self):
        self._add_single_objective_generations()
        with self.assertRaises(Exception):
            self.results.sort_best_per_generation_dataframe('minimize', score_names=['a'])

    def test_sort_best_per_generation_dataframe_multiple_objectives(self):
        self._add_multiple_objective_generations()
        self.results.sort_best_per_generation_dataframe(['minimize', 'maximize'], [0.5, 0.5], ['a', 'b'])
        df = self.results.best_per_generation_dataframe
        self.assertEqual(list(df.columns), ['generation', 'x', 'y', 'a', 'b'])
        self.assertEqual(df['generation'].iloc[0], 2)
        self.assertEqual(df['generation'].iloc[-1], 0)

    def test_sort_best_per_generation_dataframe_multiple_objectives_default_weights_and_names(self):
        self._add_multiple_objective_generations()
        self.results.sort_best_per_generation_dataframe(['minimize', 'maximize'])
        df = self.results.best_per_generation_dataframe
        self.assertEqual(list(df.columns), ['generation', 'x', 'y', 'best_score_0', 'best_score_1'])
        self.assertEqual(df['generation'].iloc[0], 2)

    def test_sort_best_per_generation_dataframe_multiple_objectives_weights_summing_one_with_float_error(self):
        for generation, score in enumerate([(5, 1, 1), (1, 10, 2)]):
            self.results.add_generation_results(generation, score, {'x': generation})
        self.results.sort_best_per_generation_dataframe(['minimize', 'maximize', 'maximize'], [0.7, 0.2, 0.1])
        self.assertEqual(self.results.best_per_generation_dataframe['generation'].iloc[0], 1)

    def test_sort_best_per_generation_dataframe_multiple_objectives_with_a_constant_objective(self):
        for generation, score in enumerate([(5, 1), (1, 1), (3, 1)]):
            self.results.add_generation_results(generation, score, {'x': generation})
        self.results.sort_best_per_generation_dataframe(['minimize', 'maximize'])
        self.assertEqual(self.results.best_per_generation_dataframe['generation'].tolist(), [1, 2, 0])

    def test_sort_best_per_generation_dataframe_multiple_objectives_wrong_inputs_fail(self):
        self._add_multiple_objective_generations()
        for direction, weights, score_names in [
            (['minimize', 'maximize'], [0.5, 0.5, 0.0], None),
            (['minimize', 'maximize'], [0.6, 0.6], None),
            (['minimize', 'maximize', 'maximize'], None, None),
            (['minimize', 'maximize'], None, ['a']),
            (['minimize', 'maximize'], 'weights', None),
            (['minimize', 'unknown'], None, None),
        ]:
            with self.assertRaises(Exception):
                Results.sort_best_per_generation_dataframe(self._copy_results(), direction, weights, score_names)

    def _copy_results(self):
        results = Results()
        results.best_per_generation_dataframe = self.results.best_per_generation_dataframe.copy()
        return results

    def test_create_last_generation_individuals_dataframe(self):
        individuals = [make_individual([1, 2], 10), make_individual([3, 4], 20)]
        self.results.create_last_generation_individuals_dataframe(5, individuals, None)
        df = self.results.last_generation_individuals_dataframe
        self.assertEqual(list(df.columns), ['generation', 'best_score', 'x', 'y'])
        self.assertEqual(df.values.tolist(), [[5, 10, 1, 2], [5, 20, 3, 4]])
        self.assertEqual(list(df.index), [0, 1])

    def test_create_last_generation_individuals_dataframe_with_score_name(self):
        individuals = [make_individual([1, 2], 10)]
        self.results.create_last_generation_individuals_dataframe(5, individuals, 'loss')
        self.assertEqual(list(self.results.last_generation_individuals_dataframe.columns), ['generation', 'loss', 'x', 'y'])

    def test_create_last_generation_individuals_dataframe_multiple_objectives(self):
        individuals = [make_individual([1, 2], (10, 0.5)), make_individual([3, 4], (20, 0.1))]
        self.results.create_last_generation_individuals_dataframe(5, individuals, ['a', 'b'])
        df = self.results.last_generation_individuals_dataframe
        self.assertEqual(list(df.columns), ['generation', 'x', 'y', 'a', 'b'])
        self.assertEqual(df['a'].tolist(), [10, 20])
        self.assertEqual(df['b'].tolist(), [0.5, 0.1])

    def test_create_last_generation_individuals_dataframe_multiple_objectives_without_names(self):
        individuals = [make_individual([1, 2], (10, 0.5))]
        self.results.create_last_generation_individuals_dataframe(5, individuals, None)
        self.assertEqual(list(self.results.last_generation_individuals_dataframe.columns), ['generation', 'x', 'y', 'best_score_0', 'best_score_1'])

    def test_create_last_generation_individuals_dataframe_is_replaced_not_appended(self):
        individuals = [make_individual([1, 2], 10)]
        self.results.create_last_generation_individuals_dataframe(5, individuals, None)
        self.results.create_last_generation_individuals_dataframe(6, individuals, None)
        self.assertEqual(len(self.results.last_generation_individuals_dataframe), 1)


if __name__ == '__main__':
    unittest.main()
