import unittest
import numpy as np

from genopt.mutation import Mutation
from genopt.parameters import Parameters
from genopt.search_space import SearchSpace

from tests.individuals import make_individual

BINARY_PARAMS = SearchSpace({'a': [0, 1], 'b': [0, 1], 'c': [0, 1], 'd': [0, 1]})


def mutate(mutation, space, genome, rng):
    # A batch of one genome.
    codes, _ = mutation.mutate(make_individual(space, genome).codes[None].copy(), rng)
    return list(space.to_dict(codes[0]).values())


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
        params = SearchSpace({'a': Parameters.suggest_int(0, 1)})
        self.assertEqual(mutate(Mutation('multiple-genes', 1.0, params), params, [0], self.rng), [1])

    def test_mutated_genes_stay_in_the_search_space(self):
        params = SearchSpace({'x': Parameters.suggest_int(0, 10), 'y': Parameters.suggest_categorical(['a', 'b', 'c']), 'z': Parameters.suggest_float(-10, 20)})
        mutation = Mutation('multiple-genes', 1.0, params)
        for _ in range(100):
            x, y, z = mutate(mutation, params, [4, 'a', 0.0], self.rng)
            self.assertTrue(0 <= x <= 10 and -10 <= z <= 20)
            self.assertIn(y, ['a', 'b', 'c'])

    def test_mutation_probability(self):
        self.assertEqual(mutate(Mutation('single-gene', 0.0, BINARY_PARAMS), BINARY_PARAMS, [0, 0, 0, 0], self.rng), [0, 0, 0, 0])
        changed = sum(mutate(Mutation('single-gene', 0.3, BINARY_PARAMS), BINARY_PARAMS, [0, 0, 0, 0], self.rng) != [0, 0, 0, 0] for _ in range(1000))
        self.assertTrue(250 < changed < 350, changed)

    def test_choice_genes_change_to_a_different_value(self):
        for values, gene in [([0, 1, 3, 10, -10], 3), (list(np.arange(5)), 2), ([3, 'auto', None], 3),
                             (Parameters.suggest_categorical(['a', 'b', 'c', 'd']), 'a'), ([0, 1], 0)]:
            space = SearchSpace({'x': values})
            for _ in range(50):
                [new_gene] = mutate(Mutation('single-gene', 1.0, space), space, [gene], self.rng)
                self.assertNotEqual(new_gene, gene)
                self.assertIn(new_gene, list(values['choices'] if isinstance(values, dict) else values))

    def test_single_possible_choice_is_kept(self):
        for values, gene in [([7], 7), (Parameters.suggest_categorical(['only']), 'only')]:
            space = SearchSpace({'x': values})
            self.assertEqual(mutate(Mutation('single-gene', 1.0, space), space, [gene], self.rng), [gene])

    def test_mutation_of_duplicate_list_values(self):
        space = SearchSpace({'d': [1, 1, 2]})
        self.assertTrue(all(mutate(Mutation('single-gene', 1.0, space), space, [1], self.rng) == [2] for _ in range(50)))

    def test_mutation_keeps_type_distinct_values(self):
        # 0 == False == 0.0, so none of them is a different value: the gene cannot change.
        space = SearchSpace({'b': [0, False, 0.0, 1]})
        results = {repr(mutate(Mutation('single-gene', 1.0, space), space, [0], self.rng)[0]) for _ in range(50)}
        self.assertEqual(results, {'1'})

    def test_changed_flags_the_rows_that_changed(self):
        space = SearchSpace({'x': Parameters.suggest_int(0, 1), 'y': [5]})  # y cannot change.
        for mutation_type in ('single-gene', 'multiple-genes'):
            codes = np.zeros((2000, 2))
            mutated, changed = Mutation(mutation_type, 0.5, space).mutate(codes.copy(), self.rng)
            np.testing.assert_array_equal(changed, (mutated != codes).any(axis=1))
            self.assertTrue(0.22 < changed.mean() < 0.28, changed.mean())  # Half the rows mutate one gene, x half the time.

    def test_unknown_mutation_type_fails(self):
        with self.assertRaises(ValueError):
            Mutation('unknown', 0.1, BINARY_PARAMS)


if __name__ == '__main__':
    unittest.main()
