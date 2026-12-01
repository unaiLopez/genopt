import numpy as np

from genopt.individual import Individual
from genopt.search_space import mutate_gene

MUTATION_TYPES = ('single-gene', 'multiple-genes')


class Mutation:
    """With probability prob_mutation, changes one gene (single-gene) or several distinct genes (multiple-genes)."""

    def __init__(self, mutation_type: str, prob_mutation: float, params: dict):
        if mutation_type not in MUTATION_TYPES:
            raise ValueError(f'Mutation type {mutation_type} not supported. Must be one of {MUTATION_TYPES}.')
        self.mutation_type = mutation_type
        self.prob_mutation = prob_mutation
        self.spaces = list(params.values())

    def mutate(self, child: Individual) -> Individual:
        if np.random.rand() < self.prob_mutation:
            for gene_index in self._genes_to_mutate(len(child)):
                child.genome[gene_index] = mutate_gene(child.genome[gene_index], self.spaces[gene_index])
        return child

    def _genes_to_mutate(self, number_of_genes: int) -> list:
        if self.mutation_type == 'single-gene':
            return [np.random.randint(number_of_genes)]
        # Between 1 and n - 1 genes (1 for single gene individuals). Distinct, so a mutation is never undone.
        number_of_mutations = np.random.randint(1, max(2, number_of_genes))
        return list(np.random.choice(number_of_genes, size=number_of_mutations, replace=False))
