import unittest

import numpy as np

from genopt.individual import Individual
from genopt.mutation import Mutation
from genopt.parameters import Parameters

class TestMutation(unittest.TestCase):
    def setUp(self):
        self.fixed_params = {
            'x': [0, 1],
            'y': [0, 1, 3, 10, -10],
            'z': [-2.1, -2.9, 1.3]
        }
        self.flexible_params = {
            'x': Parameters.suggest_int(0, 10),
            'y': Parameters.suggest_categorical(['hello', 'goodbye']),
            'z': Parameters.suggest_float(-10, 20)
        }
        self.flexible_params_multiple_categorical = {
            'x': Parameters.suggest_int(0, 10),
            'y': Parameters.suggest_categorical(['hello', 'goodbye', 'hey', 'how are you', 'hi']),
            'z': Parameters.suggest_float(-10, 20)
        }
        self.single_gene_mutation_fixed_search = Mutation('single-gene', 1.0, 'fixed_search', self.fixed_params)
        self.single_gene_mutation_flexible_search = Mutation('single-gene', 1.0, 'flexible_search', self.flexible_params)
        self.single_gene_mutation_flexible_search_multiple_categoricals = Mutation('single-gene', 1.0, 'flexible_search', self.flexible_params_multiple_categorical)

    def test_mutate_fixed_binary_param(self):
        gene_index = 0
        param = 'x'

        mutated_genome = self.single_gene_mutation_fixed_search._mutate_fixed_binary_param([0, 1, -2.9], gene_index, param)
        self.assertEqual(mutated_genome, [1, 1, -2.9])
        mutated_genome = self.single_gene_mutation_fixed_search._mutate_fixed_binary_param([1, 1, -2.9], gene_index, param)
        self.assertEqual(mutated_genome, [0, 1, -2.9])

    def test_mutate_flexible_int_param(self):
        gene_index = 0
        param = 'x'
        failures = list()
        for i in range(100):
            child_genome = [4, 'hello', -9.33]
            mutated_genome = self.single_gene_mutation_flexible_search._mutate_flexible_int_param(child_genome, gene_index, param)
            if mutated_genome[gene_index] == 4:
                failures.append(i)

        self.assertEqual(failures, list())

    def test_mutate_flexible_categorical_binary_param(self):
        gene_index = 1
        param = 'y'
        failures = list()
        for i in range(100):
            child_genome = [4, 'hello', -9.33]
            mutated_genome = self.single_gene_mutation_flexible_search._mutate_flexible_categorical_param(child_genome, gene_index, param)
            if mutated_genome[gene_index] == 'hello':
                failures.append(i)

        self.assertEqual(failures, list())
    
    def test_mutate_flexible_categorical_non_binary_param(self):
        gene_index = 1
        param = 'y'
        failures = list()
        for i in range(100):
            child_genome = [4, 'hello', -9.33]
            mutated_genome = self.single_gene_mutation_flexible_search_multiple_categoricals._mutate_flexible_categorical_param(child_genome, gene_index, param)
            if mutated_genome[gene_index] == 'hello':
                failures.append(i)
                
        self.assertEqual(failures, list())

    def test_mutate_fixed_non_binary_param(self):
        gene_index = 1
        param = 'y'
        failures = list()
        for i in range(100):
            child_genome = [0, 3, -2.1]
            mutated_genome = self.single_gene_mutation_fixed_search._mutate_fixed_non_binary_param(child_genome, gene_index, param)
            if mutated_genome[gene_index] == 3:
                failures.append(i)

        self.assertEqual(failures, list())

    def _make_child(self, params, search_space_type, genome):
        child = Individual(params, search_space_type, None)
        child.genome = list(genome)
        return child

    def test_mutate_flexible_int_binary_param(self):
        mutation = Mutation('single-gene', 1.0, 'flexible_search', {'x': Parameters.suggest_int(0, 1)})
        self.assertEqual(mutation._mutate_flexible_int_param([0], 0, 'x'), [1])
        self.assertEqual(mutation._mutate_flexible_int_param([1], 0, 'x'), [0])

    def test_mutate_fixed_non_binary_param_keeps_values_in_search_space(self):
        for _ in range(100):
            mutated_genome = self.single_gene_mutation_fixed_search._mutate_fixed_non_binary_param([0, 3, -2.1], 2, 'z')
            self.assertIn(mutated_genome[2], [-2.9, 1.3])

    def test_mutate_fixed_non_binary_param_keeps_mixed_types(self):
        mutation = Mutation('single-gene', 1.0, 'fixed_search', {'x': [3, 'auto', None]})
        seen = set()
        for _ in range(100):
            gene = mutation._mutate_fixed_non_binary_param([3], 0, 'x')[0]
            self.assertIn(gene, ['auto', None])
            seen.add(gene)
        self.assertEqual(seen, {'auto', None})

    def test_mutate_fixed_non_binary_param_with_numpy_array(self):
        mutation = Mutation('single-gene', 1.0, 'fixed_search', {'x': np.arange(5)})
        for _ in range(50):
            gene = mutation._mutate_fixed_non_binary_param([2], 0, 'x')[0]
            self.assertIn(gene, [0, 1, 3, 4])

    def test_mutations_with_a_single_possible_value_do_not_hang(self):
        fixed = Mutation('single-gene', 1.0, 'fixed_search', {'x': [7]})
        self.assertEqual(fixed._mutate_fixed_non_binary_param([7], 0, 'x'), [7])
        flexible = Mutation('single-gene', 1.0, 'flexible_search', {
            'x': Parameters.suggest_int(4, 4), 'y': Parameters.suggest_categorical(['only'])
        })
        self.assertEqual(flexible._mutate_flexible_int_param([4, 'only'], 0, 'x'), [4, 'only'])
        self.assertEqual(flexible._mutate_flexible_categorical_param([4, 'only'], 1, 'y'), [4, 'only'])

    def test_mutate_float_param_stays_in_range(self):
        for _ in range(100):
            child = self._make_child(self.flexible_params, 'flexible_search', [4, 'hello', 0.0])
            mutated = self.single_gene_mutation_flexible_search._flexible_search_mutation_process(child, 2, 'z')
            self.assertTrue(-10 <= mutated.genome[2] <= 20)

    def test_single_gene_mutation_changes_exactly_one_gene(self):
        mutation = Mutation('single-gene', 1.0, 'fixed_search', {'a': [0, 1], 'b': [0, 1], 'c': [0, 1], 'd': [0, 1]})
        for _ in range(100):
            child = mutation.mutate(self._make_child(mutation.params, 'fixed_search', [0, 0, 0, 0]))
            self.assertEqual(sum(child.genome), 1)

    def test_multiple_genes_mutation_changes_distinct_genes(self):
        # Binary genes: if the same gene was mutated twice it would be reverted.
        mutation = Mutation('multiple-genes', 1.0, 'fixed_search', {'a': [0, 1], 'b': [0, 1], 'c': [0, 1], 'd': [0, 1]})
        counts = set()
        for _ in range(300):
            child = mutation.mutate(self._make_child(mutation.params, 'fixed_search', [0, 0, 0, 0]))
            counts.add(sum(child.genome))
        self.assertEqual(counts, {1, 2, 3})

    def test_multiple_genes_mutation_in_flexible_search(self):
        mutation = Mutation('multiple-genes', 1.0, 'flexible_search', self.flexible_params_multiple_categorical)
        for _ in range(100):
            child = mutation.mutate(self._make_child(mutation.params, 'flexible_search', [4, 'hello', 0.0]))
            self.assertTrue(0 <= child.genome[0] <= 10)
            self.assertIn(child.genome[1], self.flexible_params_multiple_categorical['y']['choices'])
            self.assertTrue(-10 <= child.genome[2] <= 20)
            self.assertNotEqual(child.genome, [4, 'hello', 0.0])

    def test_multiple_genes_mutation_with_a_single_gene(self):
        for search_space_type, params in [('fixed_search', {'a': [0, 1]}), ('flexible_search', {'a': Parameters.suggest_int(0, 1)})]:
            mutation = Mutation('multiple-genes', 1.0, search_space_type, params)
            child = mutation.mutate(self._make_child(params, search_space_type, [0]))
            self.assertEqual(child.genome, [1])

    def test_mutate_respects_probability(self):
        params = {'a': [0, 1], 'b': [0, 1]}
        never = Mutation('single-gene', 0.0, 'fixed_search', params)
        for _ in range(100):
            self.assertEqual(never.mutate(self._make_child(params, 'fixed_search', [0, 0])).genome, [0, 0])

    def test_unknown_mutation_type_fails(self):
        mutation = Mutation('unknown', 0.0, 'fixed_search', self.fixed_params)
        with self.assertRaises(Exception):
            mutation.mutate(self._make_child(self.fixed_params, 'fixed_search', [0, 0, -2.1]))

    def test_get_instance_is_reconfigured_when_parameters_change(self):
        first = Mutation.getInstance('single-gene', 0.1, 'fixed_search', self.fixed_params)
        self.assertIs(first, Mutation.getInstance('single-gene', 0.1, 'fixed_search', self.fixed_params))
        second = Mutation.getInstance('multiple-genes', 0.5, 'flexible_search', self.flexible_params)
        self.assertIsNot(first, second)
        self.assertEqual((second.mutation_type, second.prob_mutation, second.search_space_type), ('multiple-genes', 0.5, 'flexible_search'))
        self.assertIs(second.params, self.flexible_params)


if __name__ == '__main__':
    unittest.main()
