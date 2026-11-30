import unittest
import random
import numpy as np

from genopt.selection import Selection


class TestSelection(unittest.TestCase):
    def setUp(self):
        random.seed(0)
        np.random.seed(0)
        # Individuals are ordered from best (0) to worst (19).
        self.individuals = list(range(20))

    def test_every_selection_returns_the_requested_number_of_pairs(self):
        for selection_type in ['roulette', 'tournament', 'ranking']:
            for number_of_parents in [0, 1, 6, 10]:
                parents = Selection(selection_type, 5).selection(self.individuals, number_of_parents)
                self.assertEqual(len(parents), number_of_parents, selection_type)
                for pair in parents:
                    self.assertEqual(len(pair), 2)

    def test_ranking_selection_pairs_best_individuals_in_order(self):
        parents = Selection('ranking', 5).selection(self.individuals, 3)
        self.assertEqual(parents, [[0, 1], [2, 3], [4, 5]])

    def test_roulette_selection_prefers_best_individuals(self):
        parents = Selection('roulette', 5).selection(self.individuals, 2000)
        selected = [individual for pair in parents for individual in pair]
        self.assertGreater(selected.count(0), selected.count(19))
        self.assertTrue(set(selected).issubset(self.individuals))

    def test_tournament_selection_can_select_every_individual(self):
        parents = Selection('tournament', 2).selection(self.individuals, 3000)
        selected = {individual for pair in parents for individual in pair}
        self.assertEqual(selected, set(self.individuals))

    def test_tournament_selection_picks_two_different_best_contestants(self):
        for pair in Selection('tournament', 5).selection(self.individuals, 500):
            self.assertLess(pair[0], pair[1])

    def test_tournament_bigger_than_population(self):
        parents = Selection('tournament', 50).selection([0, 1, 2], 5)
        self.assertEqual(parents, [[0, 1]] * 5)

    def test_tournament_size_lower_than_two_fails(self):
        with self.assertRaises(Exception):
            Selection('tournament', 1).selection(self.individuals, 2)

    def test_unknown_selection_fails(self):
        with self.assertRaises(Exception):
            Selection('unknown', 5).selection(self.individuals, 2)

    def test_get_instance_is_reconfigured_when_parameters_change(self):
        self.assertEqual(Selection.getInstance('roulette', 5).selection_type, 'roulette')
        self.assertIs(Selection.getInstance('roulette', 5), Selection.getInstance('roulette', 5))
        instance = Selection.getInstance('tournament', 3)
        self.assertEqual((instance.selection_type, instance.tournament_size), ('tournament', 3))


if __name__ == '__main__':
    unittest.main()
