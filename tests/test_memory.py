import unittest
from unittest import mock

import numpy as np

from genopt import memory
from genopt.memory import ThinnedHistory, TopSolutions
from genopt.optimizer import GeneticOptimizer
from genopt.parameters import Parameters

from tests.individuals import make_individual

PARAMS = {'x': Parameters.suggest_float(-5, 5), 'y': Parameters.suggest_float(-5, 5)}


def individual(x, y, fitness):
    ind = make_individual(PARAMS, [x, y], fitness)
    ind.id = int(x)
    return ind


class TestThinnedHistory(unittest.TestCase):
    def test_keeps_at_most_max_size_items_including_the_first_and_the_last(self):
        history = ThinnedHistory(8)
        for i in range(1000):
            history.append(i)
            items = history.items()
            self.assertLessEqual(len(items), 8)
            self.assertEqual((items[0], items[-1]), (0, i))

    def test_covers_the_whole_run_evenly(self):
        history = ThinnedHistory(8)
        for i in range(1000):
            history.append(i)
        items = history.items()
        self.assertEqual(items, sorted(items))
        gaps = np.diff(items[:-1])
        self.assertEqual(len(set(gaps)), 1)
        self.assertGreater(len(items), 4)

    def test_keeps_everything_while_it_fits(self):
        history = ThinnedHistory(10)
        for i in range(9):
            history.append(i)
        self.assertEqual(history.items(), list(range(9)))

    def test_rejects_a_size_below_two(self):
        with self.assertRaises(ValueError):
            ThinnedHistory(1)


class TestTopSolutions(unittest.TestCase):
    def test_keeps_the_best_distinct_genomes_sorted(self):
        for direction, expected in [('minimize', [0, 1, 2]), ('maximize', [9, 8, 7])]:
            with self.subTest(direction=direction):
                top = TopSolutions(3, direction)
                population = [individual(float(i), 0.0, float(i)) for i in range(10)]
                top.update(population + population[:5], generation=4)
                self.assertEqual([fitness for _, _, fitness in top.solutions()], expected)
                self.assertEqual(top.solutions()[0][0], 4)
                self.assertEqual(sorted(top.ids()), sorted(expected))

    def test_does_not_store_a_genome_twice_and_ignores_nan(self):
        top = TopSolutions(5, 'minimize')
        top.update([individual(1.0, 1.0, 3.0), individual(1.0, 1.0, 3.0), individual(2.0, 2.0, float('nan'))], 0)
        self.assertEqual(len(top.solutions()), 1)

    def test_is_bounded_over_many_updates(self):
        top = TopSolutions(10, 'minimize')
        rng = np.random.default_rng(0)
        for generation in range(300):
            xs = rng.random(20)
            top.update([individual(x, 0.0, x) for x in xs], generation)
            self.assertLessEqual(len(top.solutions()), 10)


class TestHistoryTables(unittest.TestCase):
    def test_single_objective_history_columns_and_top_solutions(self):
        optimizer = GeneticOptimizer(PARAMS, num_population=10, random_state=0, verbose=0)
        results = optimizer.optimize(lambda genes: genes['x'] ** 2, 'minimize', num_generations=6, score_names='loss')
        history = results.history_dataframe
        self.assertEqual(history['generation'].tolist(), list(range(6)))
        self.assertEqual(list(history.columns),
                         ['generation', 'num_evaluations', 'loss', 'loss_min', 'loss_q25', 'loss_median',
                                                 'loss_q75', 'loss_max'])
        self.assertTrue(history['num_evaluations'].is_monotonic_increasing)
        self.assertEqual(history['num_evaluations'].iloc[-1], results.num_evaluations)
        self.assertTrue((history['loss_min'] <= history['loss_median']).all())
        self.assertTrue((history['loss_median'] <= history['loss_max']).all())
        self.assertEqual(results.top_solutions_dataframe['loss'].iloc[0], results.best_score)
        self.assertTrue(results.top_solutions_dataframe['loss'].is_monotonic_increasing)
        self.assertEqual((results.direction, results.score_names), ('minimize', ['loss']))

    def test_multi_objective_history_has_statistics_per_objective(self):
        optimizer = GeneticOptimizer(PARAMS, num_population=10, random_state=0, verbose=0)
        results = optimizer.optimize(lambda genes: (genes['x'] ** 2, genes['y'] ** 2), ['minimize', 'maximize'],
                                     num_generations=4, score_names=['a', 'b'])
        self.assertIn('b_q75', results.history_dataframe.columns)
        self.assertEqual(results.score_names, ['a', 'b'])
        self.assertEqual(results.direction, ['minimize', 'maximize'])


class TestBoundedRuns(unittest.TestCase):
    def test_a_long_run_keeps_history_and_cache_bounded(self):
        optimizer = GeneticOptimizer(PARAMS, num_population=6, random_state=0, verbose=0, cache_size=40)
        with mock.patch.object(memory, 'HISTORY_SIZE', 50):
            results = optimizer.optimize(lambda genes: genes['x'] ** 2 + genes['y'] ** 2, 'minimize',
                                         num_generations=3000)
        self.assertLessEqual(len(results.history_dataframe), 50)
        self.assertLessEqual(len(results.best_per_generation_dataframe), 50)
        self.assertEqual(results.history_dataframe['generation'].iloc[-1], 2999)
        self.assertEqual(results.history_dataframe['generation'].iloc[0], 0)
        self.assertEqual(results.best_per_generation_dataframe['generation'].max(), 2999)
        self.assertLessEqual(len(results.top_solutions_dataframe), memory.TOP_SOLUTIONS_SIZE)

    def test_the_archive_never_exceeds_twice_its_size_in_a_long_multi_objective_run(self):
        optimizer = GeneticOptimizer(PARAMS, num_population=5, random_state=0, verbose=0)
        results = optimizer.optimize(lambda genes: (genes['x'] ** 2, (genes['x'] - 2) ** 2 + genes['y'] ** 2),
                                     ['minimize', 'minimize'], num_generations=2000)
        self.assertLessEqual(len(results.pareto_front_dataframe), 2 * 5)
        self.assertEqual(results.top_solutions_dataframe.shape[0], 0)

    def test_stored_genes_bound_the_history_size_in_high_dimensions(self):
        with mock.patch.object(memory, 'MAX_STORED_GENES', 1000):
            self.assertEqual(memory.history_size(100), 10)
            self.assertEqual(memory.history_size(1), 1000)
            self.assertEqual(memory.history_size(10_000), 2)


if __name__ == '__main__':
    unittest.main()
