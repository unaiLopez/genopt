"""Per generation statistics of a run (the data of the convergence plots)."""
import numpy as np
import pandas as pd

from typing import Any, List, NamedTuple, Union
from genopt.results import score_columns

QUANTILES = {'min': 0.0, 'q25': 0.25, 'median': 0.5, 'q75': 0.75, 'max': 1.0}
_LEVELS = np.array(list(QUANTILES.values()))


class GenerationRecord(NamedTuple):
    generation: int
    num_evaluations: int  # Calls made to the objective up to the end of this generation.
    codes: np.ndarray  # Best solution found up to this generation.
    fitness: Any
    population_scores: np.ndarray  # Rows: QUANTILES, columns: one per objective.


def record_generation(generation: int, num_evaluations: int, codes: np.ndarray, fitness: Any, population: list) -> GenerationRecord:
    scores = np.array([individual.fitness for individual in population], dtype=float).reshape(len(population), -1)
    return GenerationRecord(generation, num_evaluations, codes, fitness, quantiles(scores))


def quantiles(scores: np.ndarray) -> np.ndarray:
    """
    `np.quantile(scores, QUANTILES, axis=0)`, same values (linear interpolation, NaN for a column with a NaN), without
    its overhead, which dominates on a small population.
    """
    ordered, last = np.sort(scores, axis=0), len(scores) - 1
    position = _LEVELS * last
    below = position.astype(int)
    above = np.minimum(below + 1, last)
    t = (position - below)[:, None]
    low, high = ordered[below], ordered[above]
    step = high - low
    values = np.where(t >= 0.5, high - step * (1 - t), low + step * t)
    values[:, np.isnan(scores).any(axis=0)] = np.nan
    return values


def history_dataframe(records: List[GenerationRecord], direction: Union[str, List[str]], score_names: Union[str, List[str], None]) -> pd.DataFrame:
    """
    One row per recorded generation: `generation`, `num_evaluations`, the best score of each objective (one column
    per score) and the population statistics of each objective (`<score>_min`, `_q25`, `_median`, `_q75`, `_max`).
    """
    names = score_columns(direction, score_names)
    rows = list()
    for record in records:
        best = [record.fitness] if isinstance(direction, str) else record.fitness
        row = {'generation': record.generation, 'num_evaluations': record.num_evaluations, **dict(zip(names, best))}
        for k, name in enumerate(names):
            row.update({f'{name}_{statistic}': value for statistic, value in zip(QUANTILES, record.population_scores[:, k])})
        rows.append(row)
    return pd.DataFrame(rows)
