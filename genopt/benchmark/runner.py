"""Runs genopt (default configuration) and random search on the problems and aggregates the quality of the runs."""
import numpy as np

from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence

import genopt
from genopt import GeneticOptimizer
from genopt.benchmark.catalog import suite_problems
from genopt.benchmark.problem import Problem
from genopt.search_space import random_gene

SEEDS = {'quick': range(3), 'full': range(10)}
ANYTIME_FRACTIONS = (0.1, 0.25, 0.5, 1.0)


class TrackedObjective:
    """Wraps an objective and records every value it returns, which gives the anytime performance of a run."""

    def __init__(self, objective):
        self.objective = objective
        self.values: list = []

    def __call__(self, genes: dict):
        value = self.objective(genes)
        self.values.append(value)
        return value


def run_genopt(problem: Problem, seed: int) -> Dict[str, float]:
    """Final quality of the returned result and mean quality after 10 / 25 / 50 / 100 % of the budget."""
    tracked = TrackedObjective(problem.objective)
    optimizer = GeneticOptimizer(problem.params, verbose=0, random_state=seed)
    weights = [1 / len(problem.direction)] * len(problem.direction) if problem.is_multi_objective else None
    results = optimizer.optimize(tracked, problem.direction, weights=weights, max_evaluations=problem.budget)
    if problem.is_multi_objective:
        returned = results.pareto_front_dataframe[[f'best_score_{i}' for i in range(len(problem.direction))]].to_numpy()
    else:
        returned = [results.best_score]
    # The last generation may overshoot the budget: the 100 % checkpoint covers every evaluation, like `final`.
    checkpoints = [max(1, round(fraction * problem.budget)) for fraction in ANYTIME_FRACTIONS[:-1]] + [len(tracked.values)]
    return {'final': problem.quality(returned),
            'anytime': float(np.mean([problem.quality(tracked.values[:count]) for count in checkpoints]))}


def run_random_search(problem: Problem, seed: int) -> float:
    """Quality after `budget` uniformly random points: the reference every optimizer has to beat."""
    rng = np.random.default_rng(seed)
    values = [problem.objective({name: random_gene(space, rng) for name, space in problem.params.items()})
              for _ in range(problem.budget)]
    return problem.quality(values)


def run_one(problem: Problem, seed: int) -> Dict[str, float]:
    return {**run_genopt(problem, seed), 'random_search': run_random_search(problem, seed)}


def run(suite: str = 'full', jobs: int = 1, problems: Optional[Sequence[Problem]] = None,
        seeds: Optional[Sequence[int]] = None) -> dict:
    """
    Runs every problem with every seed (in `jobs` processes) and returns the scores of the problems, of the categories
    and of the suite. `problems` and `seeds` default to the ones of the suite (a problem may limit them with
    `seeds`). The result is deterministic.
    """
    problems = suite_problems(suite) if problems is None else list(problems)
    explicit = seeds is not None
    seeds = list(SEEDS[suite] if seeds is None else seeds)
    problem_seeds = [seeds if explicit else seeds[:problem.seeds] for problem in problems]
    tasks = [(problem, seed) for problem, its_seeds in zip(problems, problem_seeds) for seed in its_seeds]
    if jobs == 1:
        runs = [run_one(*task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            runs = list(executor.map(run_one, *zip(*tasks), chunksize=1))

    results: Dict[str, dict] = {}
    start = 0
    for problem, its_seeds in zip(problems, problem_seeds):
        problem_runs = runs[start:start + len(its_seeds)]
        start += len(its_seeds)
        results[problem.name] = {'category': problem.category,
                                 **{metric: _mean(run_[metric] for run_ in problem_runs) for metric in METRICS},
                                 'seeds': {metric: [run_[metric] for run_ in problem_runs] for metric in SEED_METRICS}}
    return {'version': genopt.__version__, 'suite': suite, 'problems': results, **_aggregate(results)}


METRICS = ('final', 'anytime', 'random_search')
SEED_METRICS = ('final', 'random_search')  # Kept per seed (digits) so the report can bootstrap confidence intervals.


def _mean(values) -> float:
    return float(np.mean(list(values)))


def _aggregate(problems: Dict[str, dict]) -> dict:
    """Category means of every metric; the suite score is the mean of the category means of the final quality."""
    categories: Dict[str, List[dict]] = {}
    for result in problems.values():
        categories.setdefault(result['category'], []).append(result)
    category_means = {category: {metric: _mean(r[metric] for r in rows) for metric in METRICS} for category, rows in categories.items()}
    return {'categories': category_means,
            'score': _mean(c['final'] for c in category_means.values()),
            'anytime_score': _mean(c['anytime'] for c in category_means.values()),
            'random_search_score': _mean(c['random_search'] for c in category_means.values())}
