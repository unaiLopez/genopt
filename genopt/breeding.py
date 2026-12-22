import numpy as np

from typing import List, NamedTuple
from genopt.crossover import CROSSOVER_POINTS, Crossover
from genopt.evaluation import Evaluator
from genopt.individual import Individual
from genopt.mutation import MUTATION_TYPES, Mutation
from genopt.pareto import to_minimization_space
from genopt.priors import MethodPrior
from genopt.search_space import SearchSpace
from genopt.selection import SELECTION_TYPES, Selection


class Brood(NamedTuple):
    """The children of a generation and, for each one, the indexes of its parents and of the methods that bred it."""
    children: List[Individual]
    parents: np.ndarray  # Shape (children, 2).
    selection: np.ndarray
    crossover: np.ndarray
    mutation: np.ndarray
    mutated: np.ndarray


class Breeder:
    """Breeds children with every selection, crossover and mutation method, and learns during a run which ones to use."""

    def __init__(self, space: SearchSpace, tournament_size: int, prob_mutation: float):
        self.space = space
        self.selection = MethodPrior([Selection(name, tournament_size) for name in SELECTION_TYPES])
        self.crossover = MethodPrior([method for method in map(Crossover, CROSSOVER_POINTS) if method.min_genes <= len(space)])
        self.mutation = MethodPrior([Mutation(name, prob_mutation, space) for name in MUTATION_TYPES])

    def offspring(self, population: List[Individual], number_of_pairs: int, directions: List[str], evaluator: Evaluator,
                  rng: np.random.Generator) -> List[Individual]:
        """Two evaluated children per pair of parents. The priors learn from them."""
        if number_of_pairs == 0:
            return []
        brood = self.breed(population, number_of_pairs, rng)
        is_new = np.array([child.key not in evaluator.cache for child in brood.children], dtype=bool)
        evaluator.evaluate(brood.children)
        self.learn(brood, is_new, population, directions)
        return brood.children

    def breed(self, population: List[Individual], number_of_pairs: int, rng: np.random.Generator) -> Brood:
        """Two children per pair of parents. The methods are drawn for each pair, and the mutation for each child."""
        selection, crossover = self.selection.choose(number_of_pairs, rng), self.crossover.choose(number_of_pairs, rng)
        mutation = self.mutation.choose(2 * number_of_pairs, rng)

        pairs = np.empty((number_of_pairs, 2), dtype=np.int64)
        for index, method in enumerate(self.selection.methods):
            chosen = np.flatnonzero(selection == index)
            if len(chosen) > 0:
                pairs[chosen] = method.select(len(population), len(chosen), rng)

        codes = np.array([individual.codes for individual in population])
        children = np.empty((2 * number_of_pairs, len(self.space)))
        for index, method in enumerate(self.crossover.methods):
            chosen = np.flatnonzero(crossover == index)
            if len(chosen) > 0:
                children[(2 * chosen[:, None] + [0, 1]).ravel()] = method.crossover(codes, pairs[chosen], self.space, rng)

        mutated = np.zeros(len(children), dtype=bool)
        for index, method in enumerate(self.mutation.methods):
            chosen = np.flatnonzero(mutation == index)
            if len(chosen) > 0:
                children[chosen], mutated[chosen] = method.mutate(children[chosen], rng)

        parents = np.repeat(pairs, 2, axis=0)
        individuals = [Individual(self.space, row, parents=(population[i].id, population[j].id), origin='mutation' if changed else 'crossover')
                       for row, (i, j), changed in zip(children, parents.tolist(), mutated)]
        return Brood(individuals, parents, np.repeat(selection, 2), np.repeat(crossover, 2), mutation, mutated)

    def learn(self, brood: Brood, is_new: np.ndarray, population: List[Individual], directions: List[str]) -> None:
        """A method succeeds when its child is a new genome better than both parents (it dominates them)."""
        children, scores = (to_minimization_space([individual.fitness for individual in individuals], directions)
                            for individuals in (brood.children, population))
        parents = scores[brood.parents.T]
        succeeded = is_new & ((children <= parents).all(axis=2) & (children < parents).any(axis=2)).all(axis=0)
        self.selection.update(brood.selection, succeeded)
        self.crossover.update(brood.crossover, succeeded)
        self.mutation.update(brood.mutation[brood.mutated], succeeded[brood.mutated])
