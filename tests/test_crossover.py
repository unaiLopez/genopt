import unittest
import numpy as np

from genopt.crossover import Crossover
from genopt.individual import Individual
from genopt.parameters import Parameters


def make_individual(genome, fitness=None):
    individual = Individual({f'p{i}': None for i in range(len(genome))}, list(genome))
    individual.fitness = fitness
    return individual


class TestCrossover(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.parent_1 = make_individual(['a0', 'a1', 'a2', 'a3', 'a4', 'a5'], fitness=1)
        self.parent_2 = make_individual(['b0', 'b1', 'b2', 'b3', 'b4', 'b5'], fitness=2)

    def _assert_n_point_childs(self, crossover_type, switches):
        for _ in range(100):
            child_1, child_2 = Crossover(crossover_type).crossover(self.parent_1, self.parent_2, self.rng)
            for index, (gene_1, gene_2) in enumerate(zip(child_1.genome, child_2.genome)):
                # Every gene keeps its position and both childs are complementary.
                self.assertEqual({gene_1, gene_2}, {f'a{index}', f'b{index}'})
            sources = [gene[0] for gene in child_1.genome]
            self.assertEqual(sum(previous != current for previous, current in zip(sources, sources[1:])), switches)
            self.assertEqual(sources[0], 'a')

    def test_sbx_children_are_in_bounds_and_keep_categorical_and_fixed_genes_from_a_parent(self):
        params = {'x': Parameters.suggest_float(-5, 5), 'n': Parameters.suggest_int(1, 100, log=True),
                  'c': Parameters.suggest_categorical(['a', 'b', 'c']), 'f': [10, 20, 30]}
        parent_1, parent_2 = Individual(params, [-4.0, 3, 'a', 10]), Individual(params, [4.5, 80, 'b', 30])
        seen = set()
        for _ in range(200):
            for child in Crossover('sbx').crossover(parent_1, parent_2, self.rng):
                x, n, c, f = child.genome
                self.assertTrue(-5 <= x <= 5 and 1 <= n <= 100 and type(n) is int)
                self.assertIn(c, ['a', 'b'])
                self.assertIn(f, [10, 30])
                seen.add(c)
        self.assertEqual(seen, {'a', 'b'})

    def test_sbx_children_keep_the_mean_of_the_parents_in_unit_space(self):
        space = Parameters.suggest_float(0, 1)
        parent_1, parent_2 = Individual({'x': space, 'y': space}, [0.4, 0.45]), Individual({'x': space, 'y': space}, [0.6, 0.55])
        checked = 0
        for _ in range(200):
            child_1, child_2 = Crossover('sbx').crossover(parent_1, parent_2, self.rng)
            for index in range(2):
                genes = (child_1.genome[index], child_2.genome[index])
                if 0 < min(genes) and max(genes) < 1:  # The mean is only kept when no child is clipped.
                    self.assertAlmostEqual(sum(genes) / 2, 0.5, places=9)
                    checked += 1
        self.assertGreater(checked, 100)

    def test_sbx_works_with_a_single_gene_and_does_not_modify_parents(self):
        params = {'x': Parameters.suggest_float(0, 1)}
        parent_1, parent_2 = Individual(params, [0.2]), Individual(params, [0.8])
        children = Crossover('sbx').crossover(parent_1, parent_2, self.rng)
        self.assertEqual((parent_1.genome, parent_2.genome), ([0.2], [0.8]))
        self.assertTrue(all(child.fitness is None and len(child) == 1 for child in children))

    def test_sbx_copies_equal_numeric_genes_unchanged(self):
        params = {'x': Parameters.suggest_float(1e-3, 1e3, log=True), 'n': Parameters.suggest_int(0, 10)}
        gene = 0.1234567891234
        parent_1, parent_2 = Individual(params, [gene, 3]), Individual(params, [gene, 3])
        for _ in range(50):
            for child in Crossover('sbx').crossover(parent_1, parent_2, self.rng):
                self.assertEqual(child.genome, [gene, 3])

    def test_one_point_crossover(self):
        self._assert_n_point_childs('one-point', 1)

    def test_two_point_crossover(self):
        self._assert_n_point_childs('two-point', 2)

    def test_three_point_crossover(self):
        self._assert_n_point_childs('three-point', 3)

    def test_one_point_crossover_uses_every_cut_point(self):
        points = {[gene[0] for gene in Crossover('one-point').crossover(self.parent_1, self.parent_2, self.rng)[0].genome].index('b') for _ in range(300)}
        self.assertEqual(points, {1, 2, 3, 4, 5})

    def test_one_point_crossover_with_two_genes(self):
        child_1, child_2 = Crossover('one-point').crossover(make_individual([1, 2]), make_individual([3, 4]), self.rng)
        self.assertEqual((child_1.genome, child_2.genome), ([1, 4], [3, 2]))

    def test_uniform_crossover_takes_each_gene_from_a_parent_and_keeps_types(self):
        parent_1, parent_2 = make_individual([1, 'auto', None, 2.5]), make_individual([2, 'sqrt', 3, 0.5])
        for _ in range(50):
            for child in Crossover('uniform').crossover(parent_1, parent_2, self.rng):
                for gene, genes in zip(child.genome, zip(parent_1.genome, parent_2.genome)):
                    self.assertIn(gene, genes)
                self.assertIsInstance(child.genome[0], int)
                self.assertIsInstance(child.genome[1], str)

    def test_crossover_does_not_modify_parents_and_childs_have_no_fitness(self):
        for crossover_type in ['one-point', 'two-point', 'three-point', 'uniform']:
            child_1, child_2 = Crossover(crossover_type).crossover(self.parent_1, self.parent_2, self.rng)
            self.assertEqual(self.parent_1.genome, ['a0', 'a1', 'a2', 'a3', 'a4', 'a5'])
            self.assertEqual(self.parent_2.genome, ['b0', 'b1', 'b2', 'b3', 'b4', 'b5'])
            self.assertEqual((self.parent_1.fitness, self.parent_2.fitness), (1, 2))
            self.assertIsNone(child_1.fitness)
            self.assertIsNone(child_2.fitness)

    def test_minimum_genome_length(self):
        for crossover_type, min_genes in [('one-point', 2), ('two-point', 3), ('three-point', 4), ('uniform', 1)]:
            crossover = Crossover(crossover_type)
            self.assertEqual(crossover.min_genes, min_genes)
            child_1, _ = crossover.crossover(make_individual(range(min_genes)), make_individual(range(min_genes)), self.rng)
            self.assertEqual(len(child_1), min_genes)
            if min_genes > 1:
                with self.assertRaises(ValueError):
                    crossover.crossover(make_individual(range(min_genes - 1)), make_individual(range(min_genes - 1)), self.rng)

    def test_unknown_crossover_type_fails(self):
        with self.assertRaises(ValueError):
            Crossover('unknown')


if __name__ == '__main__':
    unittest.main()
