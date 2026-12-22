import unittest
import numpy as np
import pandas as pd

from genopt.parameters import Parameters
from genopt.pareto import ParetoArchive
from genopt.results import Results, build_results, score_columns, to_dataframe
from genopt.search_space import SearchSpace

from tests.individuals import make_individual

SPACE = SearchSpace({'x': Parameters.suggest_int(0, 10), 'y': Parameters.suggest_int(0, 10)})
SINGLE_OBJECTIVE_HISTORY = [(generation, np.array([generation, 0.0]), score)
                            for generation, score in enumerate([5, 3, 9, 1])]


class TestResults(unittest.TestCase):

    def test_empty_results(self):
        results = Results()
        self.assertIsNone(results.best_score)
        self.assertIsNone(results.best_individual)
        self.assertIsNone(results.execution_time)
        for df in [results.best_per_generation_dataframe, results.last_generation_individuals_dataframe,
                   results.pareto_front_dataframe]:
            self.assertTrue(isinstance(df, pd.DataFrame) and df.empty)

    def test_empty_results_have_the_new_fields_empty(self):
        results = Results()
        self.assertTrue(results.history_dataframe.empty and results.top_solutions_dataframe.empty)
        self.assertEqual((results.direction, results.score_names), (None, []))

    def test_build_results_stores_direction_score_names_and_top_solutions(self):
        top = [(2, np.array([2.0, 0.0]), 1), (0, np.array([0.0, 0.0]), 5)]
        results = build_results(SPACE, SINGLE_OBJECTIVE_HISTORY, SINGLE_OBJECTIVE_HISTORY[-1:], 'minimize', 'loss',
                                '0 seconds', top_solutions=top)
        self.assertEqual((results.direction, results.score_names), ('minimize', ['loss']))
        self.assertEqual(results.top_solutions_dataframe['loss'].tolist(), [1, 5])

    def test_score_columns(self):
        self.assertEqual(score_columns('minimize', None), ['best_score'])
        self.assertEqual(score_columns('minimize', 'loss'), ['loss'])
        self.assertEqual(score_columns(['minimize', 'maximize'], None), ['best_score_0', 'best_score_1'])
        self.assertEqual(score_columns(['minimize', 'maximize'], ['a', 'b']), ['a', 'b'])

    def test_to_dataframe(self):
        df = to_dataframe([(1, np.array([2.0, 3.0]), 10)], SPACE, 'minimize', None)
        self.assertEqual(df.to_dict('records'), [{'generation': 1, 'best_score': 10, 'x': 2, 'y': 3}])
        df = to_dataframe([(1, np.array([2.0, 3.0]), (10, 0.5))], SPACE, ['minimize', 'maximize'], ['a', 'b'])
        self.assertEqual(df.to_dict('records'), [{'generation': 1, 'a': 10, 'b': 0.5, 'x': 2, 'y': 3}])
        self.assertTrue(to_dataframe([], SPACE, 'minimize', None).empty)

    def test_to_dataframe_keeps_the_types_of_the_genes(self):
        space = SearchSpace({'f': Parameters.suggest_float(0, 1), 'n': Parameters.suggest_int(0, 9),
                             'c': Parameters.suggest_categorical(['a', 'b', 'c'])})
        solutions = [(0, np.array([0.5, 3.0, 1.0]), 1.0), (1, np.array([0.25, 4.0, 2.0]), 2.0)]
        df = to_dataframe(solutions, space, 'minimize', None)
        # The same table as one built from the genes of each solution, dtypes included.
        rows = [{'generation': generation, 'best_score': score, **space.to_dict(codes)}
                for generation, codes, score in solutions]
        expected = pd.DataFrame(rows)
        pd.testing.assert_frame_equal(df, expected)
        self.assertEqual(df['c'].tolist(), ['b', 'c'])

    def test_single_objective_tables_are_sorted_from_best_to_worst(self):
        for direction, expected in [('minimize', [1, 3, 5, 9]), ('maximize', [9, 5, 3, 1])]:
            results = build_results(SPACE, SINGLE_OBJECTIVE_HISTORY, SINGLE_OBJECTIVE_HISTORY[-1:], direction, 'loss',
                                    '0 seconds')
            self.assertEqual(results.best_per_generation_dataframe['loss'].tolist(), expected)
            # The index is the position of the generation, so the original order can be restored.
            self.assertEqual(results.best_per_generation_dataframe.sort_index()['loss'].tolist(), [5, 3, 9, 1])

    def test_best_solution_is_the_last_generation_best(self):
        results = build_results(SPACE, SINGLE_OBJECTIVE_HISTORY, SINGLE_OBJECTIVE_HISTORY[-1:], 'minimize', None,
                                '0 seconds')
        self.assertEqual((results.best_score, results.best_individual, results.execution_time),
                         (1, {'x': 3, 'y': 0}, '0 seconds'))
        self.assertEqual(results.last_generation_individuals_dataframe.to_dict('records'),
                         [{'generation': 3, 'best_score': 1, 'x': 3, 'y': 0}])

    def test_multiple_objective_tables_are_ranked_with_the_archive(self):
        direction = ['minimize', 'maximize']
        weights = [0.5, 0.5]
        archive = ParetoArchive(direction, max_size=10)
        individuals = list()
        for x, fitness in enumerate([(0, 0), (10, 10), (2, 8)]):
            individual = make_individual({'x': Parameters.suggest_float(-1e9, 1e9)}, [x], fitness)
            individuals.append(individual)
        archive.update(individuals, 0)
        best = archive.best(weights)
        best_score = best.fitness
        history = [(0, np.array([0.0]), (5, 1)), (1, best.codes, best_score)]

        results = build_results(best.space, history, history[-1:], direction, None, '0 seconds', archive, weights)
        self.assertEqual(best_score, (2, 8))
        self.assertEqual(results.best_per_generation_dataframe['generation'].tolist(), [1, 0])
        front = results.pareto_front_dataframe
        self.assertEqual(list(front.columns), ['generation', 'best_score_0', 'best_score_1', 'x'])
        self.assertEqual(list(zip(front['best_score_0'], front['best_score_1']))[0], (2, 8))
        self.assertEqual(list(front.index), [0, 1, 2])


if __name__ == '__main__':
    unittest.main()
