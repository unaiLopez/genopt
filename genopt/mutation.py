import numpy as np

from typing import Tuple
from genopt.search_space import CHOICE, INT, SearchSpace, polynomial_mutation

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

    def _genes_to_mutate(self, rows: np.ndarray, number_of_genes: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        """The (row, column) of every gene to mutate."""
        if self.mutation_type == 'single-gene':
            return rows, rng.integers(number_of_genes, size=len(rows))
        # Between 1 and n - 1 genes (1 for single gene individuals). Distinct, so a mutation is never undone.
        counts = rng.integers(1, max(2, number_of_genes), size=len(rows))
        order = np.argsort(rng.random((len(rows), number_of_genes)), axis=1)
        return np.repeat(rows, counts), order[np.arange(number_of_genes) < counts[:, None]]

    def _mutate_genes(self, genes: np.ndarray, columns: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """
        Numeric genes get a polynomial mutation in the unit space: an int that would not change moves to a random
        neighbour, and stays only if it is the only value. Other genes take a different value of their list, if any.
        """
        space, new = self.space, genes.copy()
        numeric = space.kinds[columns] != CHOICE
        if numeric.any():
            values, numeric_columns = genes[numeric], columns[numeric]
            mutated = space.decode(polynomial_mutation(space.encode(values, numeric_columns), rng), numeric_columns)
            stuck = (space.kinds[numeric_columns] == INT) & (mutated == values)
            if stuck.any():
                value, stuck_columns = values[stuck], numeric_columns[stuck]
                can_go_down, can_go_up = value - 1 >= space.low[stuck_columns], value + 1 <= space.high[stuck_columns]
                up = np.where(can_go_down & can_go_up, rng.random(len(value)) < 0.5, can_go_up)
                mutated[stuck] = np.where(can_go_down | can_go_up, np.where(up, value + 1, value - 1), value)
            new[numeric] = mutated
        for index in np.flatnonzero(~numeric).tolist():  # Few genes: one by one.
            choices = self._others[columns[index]][int(genes[index])]
            if choices:
                new[index] = choices[rng.integers(len(choices))]
        return new
