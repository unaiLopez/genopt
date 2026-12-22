import numpy as np

from collections import deque
from typing import Callable, List, Optional
from genopt.breeding import Breeder
from genopt.evaluation import EvaluationCache, Evaluator
from genopt.individual import Individual
from genopt.local_search import Search, bfgs, ma_es
from genopt.pareto import to_minimization_space, weak_dominance_matrix
from genopt.priors import MethodPrior
from genopt.search_space import FLOAT, SearchSpace

MAX_ATTEMPTS_PER_INDIVIDUAL = 5
MAX_BFGS_PARAMS = 1000  # Its matrix has the square of this many numbers.
MAX_REFINED = 100  # Starts and ends of its searches that a local search remembers, so it does not repeat them.
SAME_SOLUTION = 1e-3  # In the unit space of every param.
ELITE_SHARE = 0.2  # The best solutions, whose spread is the scale of a local search.
MIN_SPREAD, MAX_SPREAD = 1e-3, 0.2


class Explorer:
    """
    Fills the part of a generation that is neither elite nor children. A prior learns which method finds better solutions:
    random individuals, the local searches (one objective and some numeric param) or, without them, more children.
    """

    def __init__(self, space: SearchSpace, directions: List[str], breeder: Breeder):
        self.space = space
        self.directions = directions
        self.breeder = breeder
        self.searches = _local_searches(space, directions[0]) if len(directions) == 1 else []
        self.prior = MethodPrior([self._random] + (self.searches or [self._more_children]))

    @property
    def parents(self) -> List[int]:
        """The ids of the solutions being refined: the next ones will descend from them."""
        return [search.best.id for search in self.searches if search.best is not None]

    def explore(self, population: List[Individual], children: List[Individual], count: int, evaluator: Evaluator,
                rng: np.random.Generator) -> List[Individual]:
        """Up to `count` evaluations. A method succeeds when it finds a solution that nothing known equals or dominates."""
        if count == 0:
            return []
        evaluations_before = evaluator.num_evaluations
        chosen = self.prior.choose(1, rng)
        found = self.prior.methods[chosen[0]](population, count, evaluator, rng)
        known, new = (to_minimization_space([individual.fitness for individual in individuals], self.directions)
                      for individuals in (population + children, found))
        self.prior.update(chosen, np.array([not weak_dominance_matrix(known, new).any(axis=0).all()]))
        if evaluator.num_evaluations == evaluations_before:
            found = found + self._random(population, count, evaluator, rng)
        return found

    def _random(self, population: List[Individual], count: int, evaluator: Evaluator, rng: np.random.Generator) -> List[Individual]:
        return evaluator.evaluate(random_individuals(self.space, count, rng, evaluator.cache))

    def _more_children(self, population: List[Individual], count: int, evaluator: Evaluator, rng: np.random.Generator) -> List[Individual]:
        return self.breeder.offspring(population, count // 2, self.directions, evaluator, rng)


class LocalSearch:
    """
    Refines the numeric params in `columns` of one solution at a time, half of the times the best one and half a random
    one. A search lasts as many generations as it needs: it pauses when its evaluations run out.
    """

    def __init__(self, method: Callable[..., Search], space: SearchSpace, columns: np.ndarray, sign: float):
        self.method, self.space, self.columns, self.sign = method, space, columns, sign
        self.best: Optional[Individual] = None  # The best solution of the search in progress, if any.
        self._refined = deque(maxlen=MAX_REFINED)

    def __call__(self, population: List[Individual], count: int, evaluator: Evaluator, rng: np.random.Generator) -> List[Individual]:
        """The improved solutions, at most one per search."""
        improved, limit = [], evaluator.num_evaluations + count
        self._parent = self.best
        attempts = MAX_ATTEMPTS_PER_INDIVIDUAL * count  # Known genomes are free, so they need their own limit.
        while attempts > 0 and evaluator.num_evaluations < limit and (self.best is not None or self._start(population, rng)):
            points = self._points[len(self._values):][:limit - evaluator.num_evaluations]
            attempts -= len(points)
            self._evaluate(points, evaluator)
            if len(self._values) == len(self._points):
                try:
                    self._points, self._values = self._search.send(np.array(self._values)), []
                except StopIteration:
                    self._refined.append(self._positions([self.best])[0])
                    if self.best is not self._parent:
                        improved.append(self.best)
                    self.best = None
        if self.best is not None and self.best is not self._parent:
            improved.append(self.best)
        return improved

    def _start(self, population: List[Individual], rng: np.random.Generator) -> bool:
        """Starts from a solution that has not been refined yet. False if there is none."""
        order = np.arange(len(population)) if rng.random() < 0.5 else rng.permutation(len(population))
        positions, refined = self._positions(population), np.array(self._refined).reshape(-1, len(self.space))
        for index in order:
            individual, position = population[index], positions[index]
            if np.isfinite(individual.fitness) and not (np.abs(refined - position).max(axis=1) < SAME_SOLUTION).any():
                break
        else:
            return False
        elite = positions[:max(2, int(ELITE_SHARE * len(population))), self.columns]
        spread = np.minimum(np.maximum(elite.std(axis=0), MIN_SPREAD), MAX_SPREAD)
        self._search = self.method(position[self.columns], self.sign * float(individual.fitness), spread, rng)
        self._points, self._values = next(self._search), []
        self._refined.append(position.copy())
        self.best = self._parent = individual
        return True

    def _evaluate(self, points: np.ndarray, evaluator: Evaluator) -> None:
        genomes = np.tile(self.best.codes, (len(points), 1))
        genomes[:, self.columns] = self.space.decode(points, self.columns)
        individuals = [Individual(self.space, codes, parents=(self._parent.id,), origin='local search') for codes in genomes]
        for individual in evaluator.evaluate(individuals):
            value = self.sign * float(individual.fitness)
            self._values.append(np.inf if np.isnan(value) else value)
            if value < self.sign * self.best.fitness:
                self.best = individual

    def _positions(self, individuals: List[Individual]) -> np.ndarray:
        """The genomes with their numeric params in the unit space. Two different choices are at least 1 apart."""
        positions, numeric = np.array([individual.codes for individual in individuals]), self.space.numeric_columns
        positions[:, numeric] = self.space.encode(positions[:, numeric], numeric)
        return positions


def _local_searches(space: SearchSpace, direction: str) -> List[LocalSearch]:
    sign = 1.0 if direction == 'minimize' else -1.0
    numeric = np.flatnonzero(space.high > space.low)
    floats = numeric[space.kinds[numeric] == FLOAT]  # An integer has no gradient.
    searches = [LocalSearch(bfgs, space, floats, sign)] if 0 < len(floats) <= MAX_BFGS_PARAMS else []
    return searches + ([LocalSearch(ma_es, space, numeric, sign)] if len(numeric) > 0 else [])


def random_individuals(space: SearchSpace, count: int, rng: np.random.Generator, cache: EvaluationCache) -> List[Individual]:
    """Random individuals avoiding evaluated genomes (a few attempts, so small search spaces still work)."""
    individuals = [Individual(space, codes) for codes in space.random(count, rng)]
    for _ in range(MAX_ATTEMPTS_PER_INDIVIDUAL - 1):
        seen, duplicated = set(), list()
        for index, individual in enumerate(individuals):
            if individual.key in cache or individual.key in seen:
                duplicated.append(index)
            seen.add(individual.key)
        if not duplicated:
            break
        for index, codes in zip(duplicated, space.random(len(duplicated), rng)):
            individuals[index] = Individual(space, codes)
    return individuals
