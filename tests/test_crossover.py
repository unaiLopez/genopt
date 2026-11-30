import unittest
import numpy as np

from genopt.crossover import Crossover
from genopt.individual import Individual


def make_individual(genome, fitness=None):
    individual = Individual({f'p{i}': None for i in range(len(genome))}, 'fixed_search', None)
    individual.genome = list(genome)
    individual.fitness = fitness
    return individual


class TestCrossover(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.parent_1 = make_individual(['a0', 'a1', 'a2', 'a3', 'a4', 'a5'], fitness=1)
        self.parent_2 = make_individual(['b0', 'b1', 'b2', 'b3', 'b4', 'b5'], fitness=2)

    def _count_switches(self, genome):
        sources = [gene[0] for gene in genome]
        return sum(1 for previous, current in zip(sources, sources[1:]) if previous != current)

    def _assert_valid_childs(self, child_1, child_2, expected_switches):
        self.assertEqual(len(child_1), 6)
        self.assertEqual(len(child_2), 6)
        for index, (gene_1, gene_2) in enumerate(zip(child_1.genome, child_2.genome)):
            # Every gene keeps its position and childs are complementary.
            self.assertEqual({gene_1, gene_2}, {f'a{index}', f'b{index}'})
        self.assertEqual(self._count_switches(child_1.genome), expected_switches)

    def test_one_point_crossover(self):
        for _ in range(100):
            child_1, child_2 = Crossover('one-point').crossover(self.parent_1, self.parent_2)
            self._assert_valid_childs(child_1, child_2, 1)
            self.assertEqual(child_1.genome[0], 'a0')
            self.assertEqual(child_2.genome[0], 'b0')

    def test_one_point_crossover_uses_every_cut_point(self):
        points = set()
        for _ in range(300):
            child_1, _ = Crossover('one-point').crossover(self.parent_1, self.parent_2)
            points.add([gene[0] for gene in child_1.genome].index('b'))
        self.assertEqual(points, {1, 2, 3, 4, 5})

    def test_one_point_crossover_with_two_genes(self):
        parent_1, parent_2 = make_individual([1, 2]), make_individual([3, 4])
        child_1, child_2 = Crossover('one-point').crossover(parent_1, parent_2)
        self.assertEqual(child_1.genome, [1, 4])
        self.assertEqual(child_2.genome, [3, 2])

    def test_two_point_crossover(self):
        for _ in range(100):
            child_1, child_2 = Crossover('two-point').crossover(self.parent_1, self.parent_2)
            self._assert_valid_childs(child_1, child_2, 2)

    def test_three_point_crossover(self):
        for _ in range(100):
            child_1, child_2 = Crossover('three-point').crossover(self.parent_1, self.parent_2)
            self._assert_valid_childs(child_1, child_2, 3)

    def test_uniform_crossover(self):
        for _ in range(100):
            child_1, child_2 = Crossover('uniform').crossover(self.parent_1, self.parent_2)
            for index, genes in enumerate(zip(child_1.genome, child_2.genome)):
                for gene in genes:
                    self.assertIn(gene, [f'a{index}', f'b{index}'])

    def test_uniform_crossover_keeps_gene_types(self):
        parent_1 = make_individual([1, 'auto', None, 2.5])
        parent_2 = make_individual([2, 'sqrt', 3, 0.5])
        for _ in range(50):
            child_1, child_2 = Crossover('uniform').crossover(parent_1, parent_2)
            for child in (child_1, child_2):
                self.assertIsInstance(child.genome[0], int)
                self.assertIsInstance(child.genome[1], str)
                self.assertIsInstance(child.genome[3], float)

    def test_crossover_does_not_modify_parents_and_resets_fitness(self):
        for crossover_type in ['one-point', 'two-point', 'three-point', 'uniform']:
            child_1, child_2 = Crossover(crossover_type).crossover(self.parent_1, self.parent_2)
            self.assertEqual(self.parent_1.genome, ['a0', 'a1', 'a2', 'a3', 'a4', 'a5'])
            self.assertEqual(self.parent_2.genome, ['b0', 'b1', 'b2', 'b3', 'b4', 'b5'])
            self.assertEqual((self.parent_1.fitness, self.parent_2.fitness), (1, 2))
            self.assertIsNone(child_1.fitness)
            self.assertIsNone(child_2.fitness)
            self.assertIsNot(child_1.genome, self.parent_1.genome)
            self.assertIsNot(child_2.genome, self.parent_2.genome)

    def test_crossover_fails_for_genomes_too_short(self):
        for crossover_type, genome_length in [('one-point', 1), ('two-point', 2), ('three-point', 3)]:
            parent_1 = make_individual(range(genome_length))
            parent_2 = make_individual(range(genome_length))
            with self.assertRaises(Exception):
                Crossover(crossover_type).crossover(parent_1, parent_2)

    def test_crossover_works_with_minimum_genome_length(self):
        for crossover_type, genome_length in [('one-point', 2), ('two-point', 3), ('three-point', 4), ('uniform', 1)]:
            parent_1 = make_individual(range(genome_length))
            parent_2 = make_individual(range(genome_length))
            child_1, child_2 = Crossover(crossover_type).crossover(parent_1, parent_2)
            self.assertEqual(len(child_1), genome_length)
            self.assertEqual(len(child_2), genome_length)

    def test_crossover_fails_for_unknown_crossover_type(self):
        with self.assertRaises(Exception):
            Crossover('unknown').crossover(self.parent_1, self.parent_2)

    def test_get_instance_is_reconfigured_when_type_changes(self):
        self.assertEqual(Crossover.getInstance('one-point').crossover_type, 'one-point')
        self.assertIs(Crossover.getInstance('one-point'), Crossover.getInstance('one-point'))
        self.assertEqual(Crossover.getInstance('uniform').crossover_type, 'uniform')


if __name__ == '__main__':
    unittest.main()
