import unittest
import numpy as np

from genopt.individual import Individual
from genopt.pareto import (ParetoArchive, crowding_distance, dominance_matrix, non_dominated_sort, pareto_order,
                           to_minimization_space, weighted_sum_scores)


def make_individual(x, fitness):
    individual = Individual({'x': None}, 'fixed_search', None)
    individual.genome = [x]
    individual.fitness = fitness
    return individual


class TestParetoFunctions(unittest.TestCase):

    def test_to_minimization_space_negates_maximized_objectives_and_nan_is_worst(self):
        scores = to_minimization_space([(1, 2), (3, float('nan'))], ['minimize', 'maximize'])
        np.testing.assert_array_equal(scores, [[1, -2], [3, np.inf]])

    def test_dominance(self):
        scores = np.array([[1, 1], [2, 2], [1, 2], [0, 3], [1, 1]])
        dominates = dominance_matrix(scores, scores)
        self.assertTrue(dominates[0, 1])      # better in both
        self.assertTrue(dominates[0, 2])      # equal in one, better in the other
        self.assertFalse(dominates[0, 3])     # trade-off
        self.assertFalse(dominates[3, 0])
        self.assertFalse(dominates[0, 4])     # equal scores do not dominate each other
        self.assertFalse(dominates[0, 0])

    def test_non_dominated_sort(self):
        scores = np.array([[1, 5], [2, 2], [5, 1], [3, 3], [6, 6], [2, 4]])
        self.assertEqual(non_dominated_sort(scores), [[0, 1, 2], [3, 5], [4]])

    def test_non_dominated_sort_with_equal_scores(self):
        self.assertEqual(non_dominated_sort(np.array([[1, 1], [1, 1], [2, 2]])), [[0, 1], [2]])

    def test_crowding_distance(self):
        distances = crowding_distance(np.array([[0.0, 4.0], [1.0, 3.0], [3.0, 1.0], [4.0, 0.0]]))
        self.assertEqual(distances[0], np.inf)
        self.assertEqual(distances[3], np.inf)
        np.testing.assert_allclose(distances[1:3], [1.5, 1.5])

    def test_crowding_distance_small_fronts_and_constant_objectives(self):
        np.testing.assert_array_equal(crowding_distance(np.array([[1.0, 2.0], [2.0, 1.0]])), [np.inf, np.inf])
        distances = crowding_distance(np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]))
        self.assertEqual(distances[1], 1.0)

    def test_pareto_order_puts_extremes_of_the_best_front_first(self):
        scores = np.array([[6, 6], [1, 5], [2.9, 3], [3, 2.9], [5, 1]])
        order = pareto_order(scores)
        self.assertEqual(set(order[:2]), {1, 4})
        self.assertEqual(set(order[2:4]), {2, 3})
        self.assertEqual(order[-1], 0)

    def test_pareto_order_does_not_depend_on_the_scale_or_on_outliers(self):
        scores = np.array([[1.0, 5.0], [2.0, 2.0], [5.0, 1.0], [3.0, 3.0]])
        with_outlier = np.vstack([scores, [1e12, 1e12]])
        self.assertEqual(pareto_order(scores)[:3], pareto_order(with_outlier)[:3])
        self.assertEqual(set(pareto_order(scores * [1, 1000])[:3]), {0, 1, 2})

    def test_weighted_sum_scores(self):
        scores = np.array([[0.0, 10.0], [10.0, 0.0], [5.0, 5.0]])
        ideal, nadir = scores.min(axis=0), scores.max(axis=0)
        np.testing.assert_allclose(weighted_sum_scores(scores, [0.5, 0.5], ideal, nadir), [0.5, 0.5, 0.5])
        np.testing.assert_allclose(weighted_sum_scores(scores, [1.0, 0.0], ideal, nadir), [1.0, 0.0, 0.5])

    def test_weighted_sum_scores_ranks_solutions_outside_a_single_point_reference(self):
        reference = np.array([1.0, 1.0])
        result = weighted_sum_scores(np.array([[1.0, 1.0], [3.0, 1.0], [2.0, 4.0]]), [0.5, 0.5], reference, reference)
        np.testing.assert_allclose(result, [0.0, -1.0, -2.0])

    def test_weighted_sum_scores_with_constant_objective_and_infinite_values(self):
        scores = np.array([[0.0, 1.0], [10.0, 1.0], [np.inf, 1.0]])
        result = weighted_sum_scores(scores[:2], [0.5, 0.5], scores[:2].min(axis=0), scores[:2].max(axis=0))
        np.testing.assert_allclose(result, [0.5, 0.0])
        result = weighted_sum_scores(scores, [0.5, 0.5], scores[:2].min(axis=0), scores[:2].max(axis=0))
        self.assertEqual(result[2], -np.inf)


class TestParetoArchive(unittest.TestCase):
    def setUp(self):
        self.archive = ParetoArchive(["minimize", "maximize"], max_size=100)

    def _fitnesses(self):
        return sorted(self.archive.fitnesses)

    def test_keeps_only_non_dominated_solutions(self):
        self.archive.update([make_individual(i, fitness) for i, fitness in enumerate([(1, 1), (2, 2), (3, 1), (0, 0)])], 0)
        self.assertEqual(self._fitnesses(), [(0, 0), (1, 1), (2, 2)])

    def test_never_loses_a_non_dominated_solution(self):
        self.archive.update([make_individual(0, (1.78, -1))], 0)
        self.archive.update([make_individual(1, (4.0, 0)), make_individual(2, (300, -10))], 1)
        self.assertEqual(self._fitnesses(), [(1.78, -1), (4.0, 0)])

    def test_removes_solutions_dominated_by_new_ones(self):
        self.archive.update([make_individual(0, (5, 1)), make_individual(1, (1, -5))], 0)
        self.archive.update([make_individual(2, (4, 2))], 1)
        self.assertEqual(self._fitnesses(), [(1, -5), (4, 2)])
        self.assertEqual(self.archive.generations[self.archive.fitnesses.index((4, 2))], 1)

    def test_equal_scores_are_stored_once(self):
        self.archive.update([make_individual(0, (1, 1)), make_individual(1, (1, 1))], 0)
        self.archive.update([make_individual(2, (1, 1))], 1)
        self.assertEqual(len(self.archive), 1)
        self.assertEqual(self.archive.genes, [{'x': 0}])

    def test_nan_objectives_are_the_worst(self):
        self.archive.update([make_individual(0, (float('nan'), 5)), make_individual(1, (1, 5))], 0)
        self.assertEqual(self.archive.genes, [{'x': 1}])

    def test_best_uses_the_weights(self):
        self.archive.update([make_individual(i, fitness) for i, fitness in enumerate([(0, 0), (10, 10), (5, 6)])], 0)
        self.assertEqual(self.archive.best([1.0, 0.0])[1], (0, 0))
        self.assertEqual(self.archive.best([0.0, 1.0])[1], (10, 10))
        self.assertEqual(self.archive.best([0.5, 0.5])[1], (5, 6))

    def test_truncation_keeps_extremes_and_removes_the_most_crowded(self):
        archive = ParetoArchive(['minimize', 'minimize'], max_size=3)
        archive.update([make_individual(i, fitness) for i, fitness in enumerate([(0, 10), (4.9, 5.1), (5, 5), (10, 0)])], 0)
        self.assertEqual(len(archive), 3)
        self.assertIn((0, 10), archive.fitnesses)
        self.assertIn((10, 0), archive.fitnesses)

    def test_protected_solutions_are_never_truncated(self):
        archive = ParetoArchive(['minimize', 'minimize'], max_size=3)
        archive.update([make_individual(i, fitness) for i, fitness in enumerate([(0, 10), (3.9, 4.1), (10, 0)])], 0)
        self.assertEqual(archive.best([0.5, 0.5])[1], (3.9, 4.1))
        archive.update([make_individual(3, (4.1, 3.9)), make_individual(4, (2, 8))], 1)
        self.assertEqual(sorted(archive.fitnesses), [(0, 10), (3.9, 4.1), (10, 0)])

    def test_protection_is_inherited_by_dominating_solutions(self):
        archive = ParetoArchive(['minimize', 'minimize'], max_size=3)
        archive.update([make_individual(i, fitness) for i, fitness in enumerate([(0, 10), (4, 4), (10, 0)])], 0)
        self.assertEqual(archive.best([0.5, 0.5])[1], (4, 4))
        archive.update([make_individual(3, (3.9, 3.9))], 1)
        archive.update([make_individual(4, (3.8, 4.2)), make_individual(5, (4.2, 3.8))], 2)
        self.assertEqual(sorted(archive.fitnesses), [(0, 10), (3.9, 3.9), (10, 0)])

    def test_to_dataframe_is_ordered_by_compromise(self):
        self.archive.update([make_individual(i, fitness) for i, fitness in enumerate([(0, 0), (10, 10), (5, 6)])], 3)
        df = self.archive.to_dataframe([0.5, 0.5], ['a', 'b'])
        self.assertEqual(list(df.columns), ['generation', 'x', 'a', 'b'])
        self.assertEqual(df['a'].tolist(), [5, 0, 10])
        self.assertEqual(df['generation'].tolist(), [3, 3, 3])
        self.assertEqual(list(self.archive.to_dataframe([0.5, 0.5], None).columns), ['generation', 'x', 'best_score_0', 'best_score_1'])


if __name__ == '__main__':
    unittest.main()
