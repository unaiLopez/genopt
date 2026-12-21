import numpy as np

from genopt.evaluation import genome_key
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

    def mutate(self, child: Individual, rng: np.random.Generator) -> Individual:
        """Mutates the child in place. Its origin becomes 'mutation' only if a gene actually changed."""
        if rng.random() < self.prob_mutation:
            for gene_index in self._genes_to_mutate(len(child), rng):
                gene = child.genome[gene_index]
                child.genome[gene_index] = mutate_gene(gene, self.spaces[gene_index], rng)
                if genome_key([gene]) != genome_key([child.genome[gene_index]]):
                    child.origin = 'mutation'
        return child

    def _genes_to_mutate(self, number_of_genes: int, rng: np.random.Generator) -> list:
        if self.mutation_type == 'single-gene':
            return [rng.integers(number_of_genes)]
        # Between 1 and n - 1 genes (1 for single gene individuals). Distinct, so a mutation is never undone.
        number_of_mutations = rng.integers(1, max(2, number_of_genes))
        return list(rng.choice(number_of_genes, size=number_of_mutations, replace=False))
