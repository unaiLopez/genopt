import unittest
import numpy as np

from genopt.selection import Selection, _distinct


class TestSelection(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        # Individuals are ordered from best (0) to worst (19).
        self.individuals = list(range(20))

    def select(self, selection, number_of_pairs, population_size=20):
        return [tuple(pair) for pair in selection.select(population_size, number_of_pairs, self.rng).tolist()]

    def test_every_selection_returns_the_requested_number_of_pairs(self):
        for selection_type in ['roulette', 'tournament', 'ranking']:
            for number_of_pairs in [0, 1, 6, 10]:
                pairs = self.select(Selection(selection_type), number_of_pairs)
                self.assertEqual(len(pairs), number_of_pairs, selection_type)
                self.assertTrue(all(len(pair) == 2 for pair in pairs))

    def test_ranking_pairs_best_individuals_in_order(self):
        self.assertEqual(self.select(Selection('ranking'), 3), [(0, 1), (2, 3), (4, 5)])

    def test_roulette_prefers_best_individuals(self):
        selected = [individual for pair in self.select(Selection('roulette'), 2000) for individual in pair]
        self.assertGreater(selected.count(0), selected.count(19))

    def test_roulette_probabilities_decrease_linearly_with_the_rank(self):
        pairs = np.array(self.select(Selection('roulette'), 50_000, population_size=4))
        frequencies = np.bincount(pairs.ravel(), minlength=4) / pairs.size
        np.testing.assert_allclose(frequencies, np.array([4, 3, 2, 1]) / 10, atol=0.005)

    def test_tournament_can_select_every_individual(self):
        pairs = self.select(Selection('tournament', 2), 3000)
        self.assertEqual({individual for pair in pairs for individual in pair}, set(self.individuals))

    def test_tournament_picks_the_two_best_different_contestants(self):
        self.assertTrue(all(pair[0] < pair[1] for pair in self.select(Selection('tournament', 5), 500)))
        self.assertEqual(self.select(Selection('tournament', 50), 2, population_size=3), [(0, 1), (0, 1)])

    def test_tournament_contestants_are_uniform(self):
        # With 2 contestants of 20, the worst individual wins only when it meets itself: never, as contestants are distinct.
        pairs = np.array(self.select(Selection('tournament', 2), 20_000))
        self.assertFalse((pairs[:, 0] == pairs[:, 1]).any())
        np.testing.assert_allclose(np.mean(pairs[:, 0] == 0), 19 / 190, atol=0.01)  # 0 is in 19 of the 190 pairs of contestants.

    def test_tournament_contestants_are_every_subset_with_the_same_probability(self):
        contestants = np.sort(_distinct(5, 3, 50_000, self.rng), axis=1)
        subsets, counts = np.unique(contestants, axis=0, return_counts=True)
        self.assertEqual(len(subsets), 10)  # C(5, 3).
        self.assertTrue((np.diff(subsets, axis=1) > 0).all())
        np.testing.assert_allclose(counts / 50_000, 0.1, atol=0.006)

    def test_a_single_individual_is_paired_with_itself(self):
        for selection_type in ['roulette', 'tournament', 'ranking']:
            self.assertEqual(self.select(Selection(selection_type), 2, population_size=1), [(0, 0), (0, 0)])

    def test_invalid_selection_fails(self):
        with self.assertRaises(ValueError):
            Selection('unknown')
        with self.assertRaises(ValueError):
            Selection('tournament', 1)


if __name__ == '__main__':
    unittest.main()
