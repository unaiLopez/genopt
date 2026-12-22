import numpy as np

from typing import Tuple
from genopt.search_space import CHOICE, INT, SearchSpace, polynomial_mutation

MUTATION_TYPES = ('single-gene', 'multiple-genes')


class Mutation:
    """With probability prob_mutation, changes one gene (single-gene) or several distinct genes (multiple-genes)."""

    def __init__(self, mutation_type: str, prob_mutation: float, space: SearchSpace):
        self.mutation_type = mutation_type
        self.prob_mutation = prob_mutation
        self.space = space

    def mutate(self, codes: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        """Mutates the genomes (rows) in place. Also returns which rows changed: a mutation can keep a gene."""
        rows = np.flatnonzero(rng.random(len(codes)) < self.prob_mutation)
        changed = np.zeros(len(codes), dtype=bool)
        if len(rows) > 0:
            rows, columns = self._genes_to_mutate(rows, codes.shape[1], rng)
            old = codes[rows, columns]
            new = self._mutate_genes(old, columns, rng)
            codes[rows, columns] = new
            changed[rows[new != old]] = True
        return codes, changed

    def _genes_to_mutate(self, rows: np.ndarray, number_of_genes: int,
                         rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        """The (row, column) of every gene to mutate."""
        if self.mutation_type == 'single-gene':
            return rows, rng.integers(number_of_genes, size=len(rows))
        # Between 1 and n - 1 genes (1 for single gene individuals). Distinct, so a mutation is never undone.
        counts = rng.integers(1, max(2, number_of_genes), size=len(rows))
        shuffled_columns = np.argsort(rng.random((len(rows), number_of_genes)), axis=1)
        is_chosen = np.arange(number_of_genes) < counts[:, None]  # The first ones of each row.
        return np.repeat(rows, counts), shuffled_columns[is_chosen]

    def _mutate_genes(self, genes: np.ndarray, columns: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """
        Numeric genes get a polynomial mutation in the unit space: an int that would not change moves to a random
        neighbour, and stays only if it is the only value. Other genes take a different value of their list, if any.
        """
        new = genes.copy()
        numeric = self.space.kinds[columns] != CHOICE
        if numeric.any():
            new[numeric] = self._mutate_numbers(genes[numeric], columns[numeric], rng)
        for index in np.flatnonzero(~numeric).tolist():  # Few genes: one by one.
            choices = self.space.other_codes(columns[index], genes[index])
            if choices:
                new[index] = choices[rng.integers(len(choices))]
        return new

    def _mutate_numbers(self, values: np.ndarray, columns: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        space = self.space
        units = space.encode(values, columns)
        mutated = space.decode(polynomial_mutation(units, rng), columns)
        stuck = (space.kinds[columns] == INT) & (mutated == values)
        if stuck.any():
            low = space.low[columns[stuck]]
            high = space.high[columns[stuck]]
            mutated[stuck] = _random_neighbours(values[stuck], low, high, rng)
        return mutated


def _random_neighbours(values: np.ndarray, low: np.ndarray, high: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each integer plus or minus 1, inside its bounds."""
    has_both = (low < values) & (values < high)
    goes_up = np.where(has_both, rng.random(len(values)) < 0.5, values < high)
    neighbours = np.where(goes_up, values + 1, values - 1)
    return np.maximum(neighbours, low)
