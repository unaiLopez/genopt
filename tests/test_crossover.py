import unittest
import numpy as np

from genopt.crossover import Crossover
from genopt.individual import Individual
from genopt.parameters import Parameters
from genopt.search_space import SearchSpace

from tests.individuals import genes, make_individual


def parents(genome_1, genome_2, fitnesses=(None, None)):
    # Each param is the list of the two genes, so both parents belong to the same space.
    space = SearchSpace({f'p{i}': [gene_1, gene_2] for i, (gene_1, gene_2) in enumerate(zip(genome_1, genome_2))})
    return make_individual(space, genome_1, fitnesses[0]), make_individual(space, genome_2, fitnesses[1])


def cross(crossover_type, parent_1, parent_2, rng):
    # A batch of one pair.
    codes = np.stack([parent_1.codes, parent_2.codes])
    children = Crossover(crossover_type).crossover(codes, np.array([[0, 1]]), parent_1.space, rng)
    return [Individual(parent_1.space, codes) for codes in children]


class TestCrossover(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        first = ['a0', 'a1', 'a2', 'a3', 'a4', 'a5']
        second = ['b0', 'b1', 'b2', 'b3', 'b4', 'b5']
        self.parent_1, self.parent_2 = parents(first, second, (1, 2))

    def _assert_n_point_childs(self, crossover_type, switches):
        for _ in range(100):
            child_1, child_2 = cross(crossover_type, self.parent_1, self.parent_2, self.rng)
            for index, (gene_1, gene_2) in enumerate(zip(genes(child_1), genes(child_2))):
                # Every gene keeps its position and both childs are complementary.
                self.assertEqual({gene_1, gene_2}, {f'a{index}', f'b{index}'})
            sources = [gene[0] for gene in genes(child_1)]
            self.assertEqual(sum(previous != current for previous, current in zip(sources, sources[1:])), switches)
            self.assertEqual(sources[0], 'a')

    def test_sbx_children_are_in_bounds_and_keep_categorical_and_fixed_genes_from_a_parent(self):
        params = {'x': Parameters.suggest_float(-5, 5), 'n': Parameters.suggest_int(1, 100, log=True),
                  'c': Parameters.suggest_categorical(['a', 'b', 'c']), 'f': [10, 20, 30]}
        space = SearchSpace(params)
        parent_1 = make_individual(space, [-4.0, 3, 'a', 10])
        parent_2 = make_individual(space, [4.5, 80, 'b', 30])
        seen = set()
        for _ in range(200):
            for child in cross('sbx', parent_1, parent_2, self.rng):
                x, n, c, f = genes(child)
                self.assertTrue(-5 <= x <= 5 and 1 <= n <= 100 and type(n) is int)
                self.assertIn(c, ['a', 'b'])
                self.assertIn(f, [10, 30])
                seen.add(c)
        self.assertEqual(seen, {'a', 'b'})

    def test_sbx_children_keep_the_mean_of_the_parents_in_unit_space(self):
        space = Parameters.suggest_float(0, 1)
        search_space = SearchSpace({'x': space, 'y': space})
        parent_1 = make_individual(search_space, [0.4, 0.45])
        parent_2 = make_individual(search_space, [0.6, 0.55])
        checked = 0
        for _ in range(200):
            child_1, child_2 = cross('sbx', parent_1, parent_2, self.rng)
            for index in range(2):
                pair = (genes(child_1)[index], genes(child_2)[index])
                if 0 < min(pair) and max(pair) < 1:  # The mean is only kept when no child is clipped.
                    self.assertAlmostEqual(sum(pair) / 2, 0.5, places=9)
                    checked += 1
        self.assertGreater(checked, 100)

    def test_sbx_works_with_a_single_gene_and_does_not_modify_parents(self):
        space = SearchSpace({'x': Parameters.suggest_float(0, 1)})
        parent_1 = make_individual(space, [0.2])
        parent_2 = make_individual(space, [0.8])
        children = cross('sbx', parent_1, parent_2, self.rng)
        self.assertEqual((genes(parent_1), genes(parent_2)), ([0.2], [0.8]))
        self.assertTrue(all(child.fitness is None and len(child) == 1 for child in children))

    def test_sbx_copies_equal_numeric_genes_unchanged(self):
        space = SearchSpace({'x': Parameters.suggest_float(1e-3, 1e3, log=True), 'n': Parameters.suggest_int(0, 10)})
        gene = 0.1234567891234
        parent_1 = make_individual(space, [gene, 3])
        parent_2 = make_individual(space, [gene, 3])
        for _ in range(50):
            for child in cross('sbx', parent_1, parent_2, self.rng):
                self.assertEqual(genes(child), [gene, 3])

    def test_one_point_crossover(self):
        self._assert_n_point_childs('one-point', 1)

    def test_two_point_crossover(self):
        self._assert_n_point_childs('two-point', 2)

    def test_three_point_crossover(self):
        self._assert_n_point_childs('three-point', 3)

    def test_one_point_crossover_uses_every_cut_point(self):
        points = set()
        for _ in range(300):
            child, _ = cross('one-point', self.parent_1, self.parent_2, self.rng)
            origins = [gene[0] for gene in genes(child)]
            points.add(origins.index('b'))
        self.assertEqual(points, {1, 2, 3, 4, 5})

    def test_one_point_crossover_with_two_genes(self):
        child_1, child_2 = cross('one-point', *parents([1, 2], [3, 4]), self.rng)
        self.assertEqual((genes(child_1), genes(child_2)), ([1, 4], [3, 2]))

    def test_uniform_crossover_takes_each_gene_from_a_parent_and_keeps_types(self):
        parent_1, parent_2 = parents([1, 'auto', None, 2.5], [2, 'sqrt', 3, 0.5])
        for _ in range(50):
            for child in cross('uniform', parent_1, parent_2, self.rng):
                for gene, pair in zip(genes(child), zip(genes(parent_1), genes(parent_2))):
                    self.assertIn(gene, pair)
                self.assertIsInstance(genes(child)[0], int)
                self.assertIsInstance(genes(child)[1], str)

    def test_crossover_does_not_modify_parents(self):
        for crossover_type in ['one-point', 'two-point', 'three-point', 'uniform', 'sbx', 'gene-pool']:
            cross(crossover_type, self.parent_1, self.parent_2, self.rng)
            self.assertEqual(genes(self.parent_1), ['a0', 'a1', 'a2', 'a3', 'a4', 'a5'])
            self.assertEqual(genes(self.parent_2), ['b0', 'b1', 'b2', 'b3', 'b4', 'b5'])

    def test_every_pair_of_a_batch_gets_its_own_cut_points(self):
        space = SearchSpace({f'x{i}': Parameters.suggest_int(0, 1) for i in range(8)})
        codes = np.stack([np.zeros(8), np.ones(8)])
        children = Crossover('three-point').crossover(codes, np.tile([0, 1], (500, 1)), space, self.rng)
        self.assertEqual(children.shape, (1000, 8))
        # Rows 2k and 2k + 1: the children of pair k.
        np.testing.assert_array_equal(children[0::2] + children[1::2], np.ones((500, 8)))
        switches = np.abs(np.diff(children[0::2], axis=1)).sum(axis=1)
        self.assertTrue((switches == 3).all() and (children[0::2, 0] == 0).all())
        self.assertGreater(len({row.tobytes() for row in children[0::2]}), 30)  # C(7, 3) = 35 possible cuts.

    def test_minimum_genome_length(self):
        expected = {'one-point': 2, 'two-point': 3, 'three-point': 4, 'uniform': 1, 'gene-pool': 1}
        for crossover_type, min_genes in expected.items():
            self.assertEqual(Crossover(crossover_type).min_genes, min_genes)
            child_1, _ = cross(crossover_type, *parents(range(min_genes), range(min_genes)), self.rng)
            self.assertEqual(len(child_1), min_genes)

    def test_gene_pool_takes_the_genes_of_the_best_fifth_with_noise_on_the_numbers(self):
        unit = Parameters.suggest_float(0, 1)
        space = SearchSpace({'x': unit, 'same': unit, 'c': list(range(50))})
        codes = np.column_stack([np.linspace(0.4, 0.9, 50), np.full(50, 0.1234567891234), np.arange(50)])
        children = Crossover('gene-pool').crossover(codes, np.tile([40, 41], (5000, 1)), space, self.rng)
        self.assertEqual(children.shape, (10_000, 3))
        self.assertEqual(set(children[:, 2]), set(range(10)))
        self.assertEqual(set(children[:, 1]), {0.1234567891234})  # A converged gene gets no noise.
        pool = codes[:10, 0]
        np.testing.assert_allclose(children[:, 0].mean(), pool.mean(), atol=0.003)
        np.testing.assert_allclose(children[:, 0].std(), np.sqrt(1 + 0.5 ** 2) * pool.std(), rtol=0.05)


if __name__ == '__main__':
    unittest.main()
