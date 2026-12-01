"""
Pareto based tools for multiple objective optimization.

All the functions work in "minimization space": objectives to maximize are negated so that a lower
value is always better. Non numeric values such as NaN are treated as the worst possible value.
"""
import numpy as np
import pandas as pd

from typing import Dict, List, Sequence, Tuple, Union


def to_minimization_space(fitnesses: Sequence[Sequence[float]], direction: List[str]) -> np.ndarray:
    scores = np.array([[float(value) for value in fitness] for fitness in fitnesses], dtype=float).reshape(-1, len(direction))
    signs = np.array([1.0 if single_direction == 'minimize' else -1.0 for single_direction in direction])
    scores = scores * signs
    scores[np.isnan(scores)] = np.inf

    return scores


def dominance_matrix(scores_a: np.ndarray, scores_b: np.ndarray) -> np.ndarray:
    """Element [i, j] is True if scores_a[i] dominates scores_b[j]."""
    a = scores_a[:, None, :]
    b = scores_b[None, :, :]
    return (a <= b).all(axis=-1) & (a < b).any(axis=-1)


def non_dominated_sort(scores: np.ndarray) -> List[List[int]]:
    """Returns the indexes of each Pareto front, from the best front (non dominated individuals) to the worst."""
    dominates = dominance_matrix(scores, scores)
    domination_count = dominates.sum(axis=0)
    remaining = np.ones(len(scores), dtype=bool)
    fronts = list()
    current_front = np.where(domination_count == 0)[0]
    while len(current_front) > 0:
        fronts.append(current_front.tolist())
        remaining[current_front] = False
        domination_count = domination_count - dominates[current_front].sum(axis=0)
        current_front = np.where((domination_count == 0) & remaining)[0]

    return fronts


def crowding_distance(scores: np.ndarray) -> np.ndarray:
    """Crowding distance of each individual of a front. Extreme individuals get an infinite distance."""
    number_of_individuals, number_of_objectives = scores.shape
    if number_of_individuals <= 2:
        return np.full(number_of_individuals, np.inf)
    distances = np.zeros(number_of_individuals)
    for k in range(number_of_objectives):
        order = np.argsort(scores[:, k], kind='stable')
        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf
        score_range = scores[order[-1], k] - scores[order[0], k]
        if score_range == 0 or not np.isfinite(score_range):
            continue
        distances[order[1:-1]] += (scores[order[2:], k] - scores[order[:-2], k]) / score_range

    return distances


def pareto_order(scores: np.ndarray) -> List[int]:
    """Orders individuals from best to worst: by Pareto front and, inside a front, by descending crowding distance."""
    order = list()
    for front in non_dominated_sort(scores):
        distances = crowding_distance(scores[front])
        order += [front[i] for i in np.argsort(-distances, kind='stable')]

    return order


def weighted_sum_scores(scores: np.ndarray, weights: List[float], ideal: np.ndarray, nadir: np.ndarray) -> np.ndarray:
    """
    Weighted sum of the objectives normalized with a fixed reference: 1 at the ideal point (best value of each
    objective) and 0 at the nadir point (worst value of each objective). Higher is better. Objectives without a
    finite range do not discriminate and contribute 0.
    """
    score_range = nadir - ideal
    valid = np.isfinite(score_range) & (score_range > 0)
    total = np.zeros(len(scores))
    for k in np.where(valid)[0]:
        if weights[k] != 0:
            # Scores outside the reference (e.g. infinite values from NaN objectives) fall below 0 or to -inf.
            total += weights[k] * (nadir[k] - scores[:, k]) / score_range[k]

    return total


class ParetoArchive:
    """
    Keeps every non dominated solution found during the optimization. An evaluated solution is either stored in
    the archive or dominated by a solution of the archive, so the best solutions are never lost.
    Solutions with exactly the same scores are stored only once (the first one found).
    """

    def __init__(self, direction: List[str]):
        self.direction = direction
        self.genes: List[Dict] = list()
        self.fitnesses: List[Tuple] = list()
        self.generations: List[int] = list()
        self.scores = np.empty((0, len(direction)))

    def __len__(self) -> int:
        return len(self.fitnesses)

    def update(self, individuals: list, generation: int) -> None:
        candidate_scores = to_minimization_space([individual.fitness for individual in individuals], self.direction)

        # Only the non dominated candidates with unique scores can enter the archive.
        unique_candidates = dict()
        for index in non_dominated_sort(candidate_scores)[0]:
            unique_candidates.setdefault(tuple(candidate_scores[index]), index)
        candidates = [index for key, index in unique_candidates.items() if not self._contains_scores(key)]
        if len(candidates) == 0:
            return
        candidate_scores = candidate_scores[candidates]

        candidates_dominated = dominance_matrix(self.scores, candidate_scores).any(axis=0)
        candidates = [index for index, dominated in zip(candidates, candidates_dominated) if not dominated]
        candidate_scores = candidate_scores[~candidates_dominated]

        archive_dominated = dominance_matrix(candidate_scores, self.scores).any(axis=0)
        keep = np.where(~archive_dominated)[0]
        self.genes = [self.genes[i] for i in keep]
        self.fitnesses = [self.fitnesses[i] for i in keep]
        self.generations = [self.generations[i] for i in keep]
        self.scores = self.scores[keep]

        for index, scores in zip(candidates, candidate_scores):
            self.genes.append(individuals[index].get_name_genome_genes())
            self.fitnesses.append(tuple(individuals[index].fitness))
            self.generations.append(generation)
        self.scores = np.vstack([self.scores, candidate_scores])

    def _contains_scores(self, scores: Tuple) -> bool:
        return len(self.scores) > 0 and bool((self.scores == np.array(scores)).all(axis=1).any())

    @property
    def ideal(self) -> np.ndarray:
        return self.scores.min(axis=0)

    @property
    def nadir(self) -> np.ndarray:
        return self.scores.max(axis=0)

    def weighted_scores(self, weights: List[float]) -> np.ndarray:
        return weighted_sum_scores(self.scores, weights, self.ideal, self.nadir)

    def best(self, weights: List[float]) -> Tuple[Dict, Tuple]:
        """Best compromise solution according to the weights."""
        best_index = int(np.argmax(self.weighted_scores(weights)))
        return self.genes[best_index], self.fitnesses[best_index]

    def to_dataframe(self, weights: List[float], score_names: Union[List[str], None]) -> pd.DataFrame:
        """Pareto front ordered from the best to the worst compromise according to the weights."""
        names = score_names if score_names is not None else [f'best_score_{i}' for i in range(len(self.direction))]
        rows = list()
        for generation, genes, fitness in zip(self.generations, self.genes, self.fitnesses):
            row = {'generation': generation}
            row.update(genes)
            row.update(dict(zip(names, fitness)))
            rows.append(row)
        order = np.argsort(-self.weighted_scores(weights), kind='stable')

        return pd.DataFrame(rows).iloc[order].reset_index(drop=True)
