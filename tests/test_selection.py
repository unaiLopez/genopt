import unittest
import numpy as np

from genopt.selection import Selection


class TestSelection(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        # Individuals are ordered from best (0) to worst (19).
        self.individuals = list(range(20))

    def test_every_selection_returns_the_requested_number_of_pairs(self):
        for selection_type in ['roulette', 'tournament', 'ranking']:
            for number_of_pairs in [0, 1, 6, 10]:
                pairs = Selection(selection_type).select(self.individuals, number_of_pairs, self.rng)
                self.assertEqual(len(pairs), number_of_pairs, selection_type)
                self.assertTrue(all(len(pair) == 2 for pair in pairs))

    def test_ranking_pairs_best_individuals_in_order(self):
        self.assertEqual(Selection('ranking').select(self.individuals, 3, self.rng), [(0, 1), (2, 3), (4, 5)])

    def test_roulette_prefers_best_individuals(self):
        selected = [individual for pair in Selection('roulette').select(self.individuals, 2000, self.rng) for individual in pair]
        self.assertGreater(selected.count(0), selected.count(19))

    def test_tournament_can_select_every_individual(self):
        pairs = Selection('tournament', 2).select(self.individuals, 3000, self.rng)
        self.assertEqual({individual for pair in pairs for individual in pair}, set(self.individuals))

    def test_tournament_picks_the_two_best_different_contestants(self):
        self.assertTrue(all(pair[0] < pair[1] for pair in Selection('tournament', 5).select(self.individuals, 500, self.rng)))
        self.assertEqual(Selection('tournament', 50).select([0, 1, 2], 2, self.rng), [(0, 1), (0, 1)])

    def test_invalid_selection_fails(self):
        with self.assertRaises(ValueError):
            Selection('unknown')
        with self.assertRaises(ValueError):
            Selection('tournament', 1)


if __name__ == '__main__':
    unittest.main()
