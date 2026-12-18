import numpy as np
import pandas as pd

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
from genopt.pareto import ParetoArchive, to_minimization_space

# A solution of the optimization: (generation, genes, fitness).
Solution = Tuple[int, Dict, Any]


@dataclass
class Results:
    best_score: Any = None
    best_individual: Optional[dict] = None
    execution_time: Optional[str] = None
    best_per_generation_dataframe: pd.DataFrame = field(default_factory=pd.DataFrame)
    last_generation_individuals_dataframe: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Multiple objective optimization only: non dominated solutions, from the best to the worst compromise.
    pareto_front_dataframe: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Number of calls made to the objective.
    num_evaluations: int = 0


def build_results(best_per_generation: List[Solution], last_generation: List[Solution], direction: Union[str, List[str]],
                  score_names: Union[str, List[str], None], execution_time: str,
                  archive: Optional[ParetoArchive] = None, weights: Optional[List[float]] = None,
                  num_evaluations: int = 0) -> Results:
    """
    The best solution is the best one of the last generation. Tables are sorted from best to worst solution.
    For multiple objectives they are ranked with the archive as reference, so their first rows are the best solution.
    """
    _, best_individual, best_score = best_per_generation[-1]
    results = Results(best_score, best_individual, execution_time, num_evaluations=num_evaluations)
    results.last_generation_individuals_dataframe = to_dataframe(last_generation, direction, score_names)
    best_per_generation_dataframe = to_dataframe(best_per_generation, direction, score_names)

    if archive is None:
        score_name = score_columns(direction, score_names)[0]
        results.best_per_generation_dataframe = best_per_generation_dataframe.sort_values(score_name, ascending=direction == 'minimize', kind='stable')
    else:
        results.best_per_generation_dataframe = best_per_generation_dataframe.iloc[_ranking(best_per_generation, archive, weights)]
        pareto_front_dataframe = to_dataframe(archive.solutions, direction, score_names)
        results.pareto_front_dataframe = pareto_front_dataframe.iloc[_ranking(archive.solutions, archive, weights)].reset_index(drop=True)

    return results


def score_columns(direction: Union[str, List[str]], score_names: Union[str, List[str], None]) -> List[str]:
    if isinstance(direction, str):
        return [score_names or 'best_score']
    return score_names or [f'best_score_{i}' for i in range(len(direction))]


def to_dataframe(solutions: List[Solution], direction: Union[str, List[str]], score_names: Union[str, List[str], None]) -> pd.DataFrame:
    """One row per solution with the columns: generation, one column per score and one column per param."""
    names = score_columns(direction, score_names)
    records = list()
    for generation, genes, fitness in solutions:
        scores = [fitness] if isinstance(direction, str) else fitness
        records.append({'generation': generation, **dict(zip(names, scores)), **genes})
    return pd.DataFrame(records)


def _ranking(solutions: List[Solution], archive: ParetoArchive, weights: List[float]) -> np.ndarray:
    scores = to_minimization_space([fitness for _, _, fitness in solutions], archive.direction)
    return np.argsort(-archive.weighted_scores(scores, weights), kind='stable')
