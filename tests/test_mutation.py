import unittest
import numpy as np

from genopt.individual import Individual
from genopt.mutation import Mutation
from genopt.parameters import Parameters

BINARY_PARAMS = {'a': [0, 1], 'b': [0, 1], 'c': [0, 1], 'd': [0, 1]}


def mutate(mutation, params, genome, rng):
    return mutation.mutate(Individual(params, None, list(genome)), rng).genome


class TestMutation(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_single_gene_mutation_changes_exactly_one_gene(self):
        mutation = Mutation('single-gene', 1.0, BINARY_PARAMS)
        self.assertTrue(all(sum(mutate(mutation, BINARY_PARAMS, [0, 0, 0, 0], self.rng)) == 1 for _ in range(100)))

    def test_multiple_genes_mutation_changes_between_one_and_n_minus_one_distinct_genes(self):
        # Binary genes: a gene mutated twice would be reverted.
        mutation = Mutation('multiple-genes', 1.0, BINARY_PARAMS)
        self.assertEqual({sum(mutate(mutation, BINARY_PARAMS, [0, 0, 0, 0], self.rng)) for _ in range(300)}, {1, 2, 3})

    def test_multiple_genes_mutation_with_a_single_gene(self):
        params = {'a': Parameters.suggest_int(0, 1)}
        self.assertEqual(mutate(Mutation('multiple-genes', 1.0, params), params, [0], self.rng), [1])

    def test_mutated_genes_stay_in_the_search_space(self):
        params = {'x': Parameters.suggest_int(0, 10), 'y': Parameters.suggest_categorical(['a', 'b', 'c']), 'z': Parameters.suggest_float(-10, 20)}
        mutation = Mutation('multiple-genes', 1.0, params)
        for _ in range(100):
            x, y, z = mutate(mutation, params, [4, 'a', 0.0], self.rng)
            self.assertTrue(0 <= x <= 10 and -10 <= z <= 20)
            self.assertIn(y, ['a', 'b', 'c'])

    def test_mutation_probability(self):
        self.assertEqual(mutate(Mutation('single-gene', 0.0, BINARY_PARAMS), BINARY_PARAMS, [0, 0, 0, 0], self.rng), [0, 0, 0, 0])
        changed = sum(mutate(Mutation('single-gene', 0.3, BINARY_PARAMS), BINARY_PARAMS, [0, 0, 0, 0], self.rng) != [0, 0, 0, 0] for _ in range(1000))
        self.assertTrue(250 < changed < 350, changed)

    def test_unknown_mutation_type_fails(self):
        with self.assertRaises(ValueError):
            Mutation('unknown', 0.1, BINARY_PARAMS)


if __name__ == '__main__':
    unittest.main()
