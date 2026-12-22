import numpy as np

from collections import deque
from typing import Callable, List, Optional
from genopt.breeding import Breeder
from genopt.evaluation import EvaluationCache, Evaluator
from genopt.individual import Individual
from genopt.local_search import Search, bfgs, ma_es
from genopt.pareto import scores_of, weak_dominance_matrix
from genopt.priors import MethodPrior
from genopt.search_space import FLOAT, SearchSpace

MAX_ATTEMPTS_PER_INDIVIDUAL = 5
MAX_BFGS_PARAMS = 1000  # Its matrix has the square of this many numbers.
MAX_REFINED = 100  # Starts and ends of its searches that a local search remembers, so it does not repeat them.
SAME_SOLUTION = 1e-3  # In the unit space of every param.
ELITE_SHARE = 0.2  # The best solutions, whose spread is the scale of a local search.
MIN_SPREAD = 1e-3
MAX_SPREAD = 0.2


class Explorer:
    """
    Fills the part of a generation that is neither elite nor children. A prior learns which method finds better
    solutions: random individuals, the local searches (one objective and some numeric param) or, without them, more
    children.
    """

    def __init__(self, space: SearchSpace, directions: List[str], breeder: Breeder):
        self.space = space
        self.directions = directions
        self.breeder = breeder
        self.searches = _local_searches(space, directions[0]) if len(directions) == 1 else []
        alternatives = self.searches or [self._more_children]
        self.prior = MethodPrior([self._random] + alternatives)

    @property
    def parents(self) -> List[int]:
        """The ids of the solutions being refined: the next ones will descend from them."""
        return [search.best.id for search in self.searches if search.best is not None]

    def explore(self, population: List[Individual], children: List[Individual], count: int, evaluator: Evaluator,
                rng: np.random.Generator) -> List[Individual]:
        """
        Up to `count` evaluations. A method succeeds when it finds a solution that nothing known equals or dominates.
        """
        if count == 0:
            return []
        evaluations_before = evaluator.num_evaluations
        chosen = self.prior.choose(1, rng)
        method = self.prior.methods[chosen[0]]
        found = method(population, count, evaluator, rng)
        succeeded = self._improves(population + children, found)
        self.prior.update(chosen, np.array([succeeded]))
        if evaluator.num_evaluations == evaluations_before:
            found = found + self._random(population, count, evaluator, rng)
        return found

    def _improves(self, known: List[Individual], found: List[Individual]) -> bool:
        """True if nothing known equals or dominates some of the solutions found."""
        matches = weak_dominance_matrix(scores_of(known, self.directions), scores_of(found, self.directions))
        is_matched = matches.any(axis=0)
        return not is_matched.all()

    def _random(self, population: List[Individual], count: int, evaluator: Evaluator,
                rng: np.random.Generator) -> List[Individual]:
        individuals = random_individuals(self.space, count, rng, evaluator.cache)
        return evaluator.evaluate(individuals)

    def _more_children(self, population: List[Individual], count: int, evaluator: Evaluator,
                       rng: np.random.Generator) -> List[Individual]:
        return self.breeder.offspring(population, count // 2, self.directions, evaluator, rng)


class LocalSearch:
    """
    Refines the numeric params in `columns` of one solution at a time, half of the times the best one and half a random
    one. A search lasts as many generations as it needs: it pauses when its evaluations run out.
    """

    def __init__(self, method: Callable[..., Search], space: SearchSpace, columns: np.ndarray, sign: float):
        self.method = method
        self.space = space
        self.columns = columns
        self.sign = sign
        self.best: Optional[Individual] = None  # The best solution of the search in progress, if any.
        self._refined = deque(maxlen=MAX_REFINED)

    def __call__(self, population: List[Individual], count: int, evaluator: Evaluator,
                 rng: np.random.Generator) -> List[Individual]:
        """The improved solutions, at most one per search."""
        improved = []
        limit = evaluator.num_evaluations + count
        self._parent = self.best
        attempts = MAX_ATTEMPTS_PER_INDIVIDUAL * count  # Known genomes are free, so they need their own limit.
        while attempts > 0 and evaluator.num_evaluations < limit:
            if self.best is None and not self._start(population, rng):
                break
            remaining = limit - evaluator.num_evaluations
            points = self._points[len(self._values):][:remaining]
            attempts -= len(points)
            self._evaluate(points, evaluator)
            if len(self._values) < len(self._points):
                continue
            finished = self._advance()
            if finished:
                improved += self._improvement()
                self._refined.append(self._positions([self.best])[0])
                self.best = None
        return improved + self._improvement()

    def _improvement(self) -> List[Individual]:
        """The best solution of the search in progress, if it improves the one it had when this generation began."""
        if self.best is None or self.best is self._parent:
            return []
        return [self.best]

    def _advance(self) -> bool:
        """Gives the values to the search and gets its next points. True if it has finished."""
        try:
            self._points = self._search.send(np.array(self._values))
        except StopIteration:
            return True
        self._values = []
        return False

    def _start(self, population: List[Individual], rng: np.random.Generator) -> bool:
        """Starts from a solution that has not been refined yet. False if there is none."""
        from_the_best = rng.random() < 0.5
        order = np.arange(len(population)) if from_the_best else rng.permutation(len(population))
        positions = self._positions(population)
        start = self._first_not_refined(population, positions, order)
        if start is None:
            return False

        individual = population[start]
        position = positions[start]
        value = self.sign * float(individual.fitness)
        elite_size = max(2, int(ELITE_SHARE * len(population)))
        elite = positions[:elite_size, self.columns]
        spread = np.minimum(np.maximum(elite.std(axis=0), MIN_SPREAD), MAX_SPREAD)
        self._search = self.method(position[self.columns], value, spread, rng)
        self._points = next(self._search)
        self._values = []
        self._refined.append(position.copy())
        self.best = individual
        self._parent = individual
        return True

    def _first_not_refined(self, population: List[Individual], positions: np.ndarray,
                           order: np.ndarray) -> Optional[int]:
        """The first index in `order` of a solution with a finite score and far from the ones already refined."""
        refined = np.array(self._refined).reshape(-1, len(self.space))
        for index in order:
            if not np.isfinite(population[index].fitness):
                continue
            distances = np.abs(refined - positions[index]).max(axis=1)
            if not (distances < SAME_SOLUTION).any():
                return index
        return None

    def _evaluate(self, points: np.ndarray, evaluator: Evaluator) -> None:
        genomes = np.tile(self.best.codes, (len(points), 1))
        genomes[:, self.columns] = self.space.decode(points, self.columns)
        parents = (self._parent.id,)
        individuals = [Individual(self.space, codes, parents=parents, origin='local search') for codes in genomes]
        for individual in evaluator.evaluate(individuals):
            value = self.sign * float(individual.fitness)
            self._values.append(np.inf if np.isnan(value) else value)
            if value < self.sign * self.best.fitness:
                self.best = individual

    def _positions(self, individuals: List[Individual]) -> np.ndarray:
        """The genomes with their numeric params in the unit space. Two different choices are at least 1 apart."""
        numeric = self.space.numeric_columns
        positions = np.array([individual.codes for individual in individuals])
        positions[:, numeric] = self.space.encode(positions[:, numeric], numeric)
        return positions


def _local_searches(space: SearchSpace, direction: str) -> List[LocalSearch]:
    sign = 1.0 if direction == 'minimize' else -1.0
    numeric = np.flatnonzero(space.high > space.low)
    floats = numeric[space.kinds[numeric] == FLOAT]  # An integer has no gradient.
    searches = []
    if 0 < len(floats) <= MAX_BFGS_PARAMS:
        searches.append(LocalSearch(bfgs, space, floats, sign))
    if len(numeric) > 0:
        searches.append(LocalSearch(ma_es, space, numeric, sign))
    return searches


def random_individuals(space: SearchSpace, count: int, rng: np.random.Generator,
                       cache: EvaluationCache) -> List[Individual]:
    """Random individuals avoiding evaluated genomes (a few attempts, so small search spaces still work)."""
    individuals = [Individual(space, codes) for codes in space.random(count, rng)]
    for _ in range(MAX_ATTEMPTS_PER_INDIVIDUAL - 1):
        seen = set()
        duplicated = []
        for index, individual in enumerate(individuals):
            if individual.key in cache or individual.key in seen:
                duplicated.append(index)
            seen.add(individual.key)
        if not duplicated:
            break
        replacements = space.random(len(duplicated), rng)
        for index, codes in zip(duplicated, replacements):
            individuals[index] = Individual(space, codes)
    return individuals
