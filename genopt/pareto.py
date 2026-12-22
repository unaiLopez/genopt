"""
Pareto tools for multiple objective optimization.

Scores are handled in "minimization space": objectives to maximize are negated, so lower is always better.
NaN scores are the worst possible value.
"""
import numpy as np

from typing import List, Sequence, Tuple
from genopt.individual import Individual


def to_minimization_space(fitnesses: Sequence[Sequence[float]], direction: List[str]) -> np.ndarray:
    signs = [1.0 if single_direction == 'minimize' else -1.0 for single_direction in direction]
    scores = np.array(fitnesses, dtype=float).reshape(-1, len(direction)) * signs
    scores[np.isnan(scores)] = np.inf
    return scores


def scores_of(individuals: List[Individual], direction: List[str]) -> np.ndarray:
    """The scores of evaluated individuals, one per row, in minimization space."""
    fitnesses = [individual.fitness for individual in individuals]
    return to_minimization_space(fitnesses, direction)


def weak_dominance_matrix(scores_a: np.ndarray, scores_b: np.ndarray) -> np.ndarray:
    """Element [i, j] is True if scores_a[i] is at least as good as scores_b[j] in every objective."""
    # Comparing objective by objective is much faster than reducing a 3D array over the objectives.
    result = np.ones((len(scores_a), len(scores_b)), dtype=bool)
    for k in range(scores_a.shape[1]):
        result &= scores_a[:, k, None] <= scores_b[None, :, k]
    return result


def dominance_matrix(scores_a: np.ndarray, scores_b: np.ndarray) -> np.ndarray:
    """Element [i, j] is True if scores_a[i] dominates scores_b[j]: as good in every objective and better in one."""
    return weak_dominance_matrix(scores_a, scores_b) & ~weak_dominance_matrix(scores_b, scores_a).T


def non_dominated_sort(scores: np.ndarray) -> List[List[int]]:
    """Indexes of each Pareto front, from the best front (non dominated solutions) to the worst."""
    dominates = dominance_matrix(scores, scores)
    domination_count = dominates.sum(axis=0)
    remaining = np.ones(len(scores), dtype=bool)
    fronts = list()
    front = np.where(domination_count == 0)[0]
    while len(front) > 0:
        fronts.append(front.tolist())
        remaining[front] = False
        domination_count -= dominates[front].sum(axis=0)
        front = np.where((domination_count == 0) & remaining)[0]
    return fronts


def crowding_distance(scores: np.ndarray) -> np.ndarray:
    """How isolated each solution of a front is. The extremes of the front get an infinite distance."""
    if len(scores) <= 2:
        return np.full(len(scores), np.inf)
    distances = np.zeros(len(scores))
    for k in range(scores.shape[1]):
        order = np.argsort(scores[:, k], kind='stable')
        ordered = scores[order, k]
        distances[order[[0, -1]]] = np.inf
        score_range = ordered[-1] - ordered[0]
        if np.isfinite(score_range) and score_range > 0:
            gaps = ordered[2:] - ordered[:-2]  # Between the two neighbours of each solution.
            distances[order[1:-1]] += gaps / score_range
    return distances


def pareto_order(scores: np.ndarray) -> List[int]:
    """Indexes from best to worst: by Pareto front and, inside a front, by descending crowding distance (NSGA-II)."""
    order = list()
    for front in non_dominated_sort(scores):
        distances = crowding_distance(scores[front])
        order += [front[i] for i in np.argsort(-distances, kind='stable')]
    return order


def weighted_sum_scores(scores: np.ndarray, weights: List[float], ideal: np.ndarray, nadir: np.ndarray) -> np.ndarray:
    """
    Weighted sum of the objectives normalized with a fixed reference: 1 at the ideal point (best value of each
    objective) and 0 at the nadir point (worst value of each objective). Higher is better. Objectives without a
    finite range contribute 0.
    """
    total = np.zeros(len(scores))
    for k, weight in enumerate(weights):
        score_range = nadir[k] - ideal[k]
        if weight != 0 and np.isfinite(score_range):
            # With a zero range (every reference solution has the same value) solutions outside the reference
            # are still ranked by their distance to it. Infinite scores (e.g. NaN objectives) give -inf.
            divisor = score_range if score_range > 0 else 1.0
            total += weight * (nadir[k] - scores[:, k]) / divisor
    return total


class ParetoArchive:
    """
    Non dominated solutions found during the optimization, as (generation, codes, fitness) tuples.

    It keeps up to max_size solutions: when it is full, the most crowded solutions are removed so the front stays
    well spread. Solutions with the same scores are stored once (the first one found).
    Protected solutions can make it grow beyond max_size, but never beyond 2 * max_size: past it
    only the current best solution stays protected.

    Solutions returned by best() are protected: they are never removed for crowding and, when a new solution
    dominates them, the new solution inherits the protection. So every best solution reported is either in the
    archive or dominated by a solution of the archive, and the final best solution is the best of them all.
    """

    def __init__(self, direction: List[str], max_size: int):
        self.direction = direction
        self.max_size = max_size
        self._solutions: List[Tuple[int, Individual]] = list()  # (generation, individual)
        self.scores = np.empty((0, len(direction)))
        self.protected = np.empty(0, dtype=bool)
        self._is_best = np.empty(0, dtype=bool)  # The solution returned by the last call of best().

    def __len__(self) -> int:
        return len(self._solutions)

    @property
    def solutions(self) -> List[Tuple[int, np.ndarray, Tuple]]:
        """(generation, codes, fitness) of every solution."""
        return [(generation, individual.codes, tuple(individual.fitness)) for generation, individual in self._solutions]

    @property
    def ids(self) -> List[int]:
        """The id of the individual of each solution."""
        return [individual.id for _, individual in self._solutions]

    def update(self, individuals: list, generation: int) -> None:
        scores = scores_of(individuals, self.direction)

        # Candidates: the non dominated individuals, one per distinct score, that no archived solution matches.
        front = non_dominated_sort(scores)[0]
        _, first_of_each_score = np.unique(scores[front], axis=0, return_index=True)
        candidates = [front[i] for i in sorted(first_of_each_score)]
        matched = weak_dominance_matrix(self.scores, scores[candidates]).any(axis=0)
        candidates = [index for index, is_matched in zip(candidates, matched) if not is_matched]
        if len(candidates) == 0:
            return

        dominated = dominance_matrix(scores[candidates], self.scores)
        inherits_protection = dominated[:, self.protected].any(axis=1)
        self._keep(~dominated.any(axis=0))
        self._solutions += [(generation, individuals[i]) for i in candidates]
        self.scores = np.vstack([self.scores, scores[candidates]])
        self.protected = np.concatenate([self.protected, inherits_protection])
        self._is_best = np.concatenate([self._is_best, np.zeros(len(candidates), dtype=bool)])
        self._truncate()

    def best(self, weights: List[float]) -> Individual:
        """The best compromise according to the weights. The solution becomes protected."""
        best_index = int(np.argmax(self.weighted_scores(self.scores, weights)))
        self.protected[best_index] = True
        self._is_best = np.arange(len(self)) == best_index
        return self._solutions[best_index][1]

    def weighted_scores(self, scores: np.ndarray, weights: List[float]) -> np.ndarray:
        """Weighted sum scores (higher is better) using the archive as reference, so any solutions are comparable."""
        return weighted_sum_scores(scores, weights, self.scores.min(axis=0), self.scores.max(axis=0))

    def _truncate(self) -> None:
        # Extreme and protected solutions are kept, so max_size is a soft limit...
        self._remove_most_crowded(len(self) - self.max_size, protected=self.protected, keep_extremes=True)
        # ...but twice max_size is not: past it only the current best solution is protected.
        self._remove_most_crowded(len(self) - 2 * self.max_size, protected=self._is_best, keep_extremes=False)

    def _remove_most_crowded(self, excess: int, protected: np.ndarray, keep_extremes: bool) -> None:
        if excess <= 0:
            return
        distances = crowding_distance(self.scores)
        if not keep_extremes:
            distances = np.nan_to_num(distances, posinf=np.finfo(float).max)
        distances[protected] = np.inf
        most_crowded = np.argsort(distances, kind='stable')[:excess]
        removable = np.isfinite(distances[most_crowded])
        keep = np.ones(len(self), dtype=bool)
        keep[most_crowded[removable]] = False
        self._keep(keep)

    def _keep(self, mask: np.ndarray) -> None:
        self._solutions = [solution for solution, keep in zip(self._solutions, mask) if keep]
        self.scores = self.scores[mask]
        self.protected = self.protected[mask]
        self._is_best = self._is_best[mask]
