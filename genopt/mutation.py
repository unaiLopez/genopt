import numpy as np

from genopt.individual import Individual
from genopt.search_space import CHOICE, INT, SearchSpace, mutate_gene

MUTATION_TYPES = ('single-gene', 'multiple-genes')


class Mutation:
    """With probability prob_mutation, changes one gene (single-gene) or several distinct genes (multiple-genes)."""

    def __init__(self, mutation_type: str, prob_mutation: float, space: SearchSpace):
        if mutation_type not in MUTATION_TYPES:
            raise ValueError(f'Mutation type {mutation_type} not supported. Must be one of {MUTATION_TYPES}.')
        self.mutation_type = mutation_type
        self.prob_mutation = prob_mutation
        self.space = space
        others = iter(space.others)
        self._others = [next(others) if kind == CHOICE else None for kind in space.kinds]  # Per column.

    def mutate(self, child: Individual, rng: np.random.Generator) -> Individual:
        """Mutates the child in place. Its origin becomes 'mutation' only if a gene actually changed."""
        if rng.random() < self.prob_mutation:
            for column in self._genes_to_mutate(len(child), rng):
                code = child.codes[column]
                child.codes[column] = self._mutate_code(column, code, rng)
                if child.codes[column] != code:
                    child.origin = 'mutation'
        return child

    def _mutate_code(self, column: int, code: float, rng: np.random.Generator) -> float:
        """Numeric genes: see `mutate_gene`. Other genes take a different value of their list, if there is one."""
        others = self._others[column]
        if others is None:
            gene = int(code) if self.space.kinds[column] == INT else float(code)
            return mutate_gene(gene, self.space.spaces[column], rng)
        choices = others[int(code)]
        return choices[rng.integers(len(choices))] if choices else code

    def _genes_to_mutate(self, number_of_genes: int, rng: np.random.Generator) -> list:
        if self.mutation_type == 'single-gene':
            return [rng.integers(number_of_genes)]
        # Between 1 and n - 1 genes (1 for single gene individuals). Distinct, so a mutation is never undone.
        number_of_mutations = rng.integers(1, max(2, number_of_genes))
        return list(rng.choice(number_of_genes, size=number_of_mutations, replace=False))
