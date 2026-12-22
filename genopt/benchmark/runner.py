"""Runs genopt (default configuration) and random search on the problems and aggregates the quality of the runs."""
import numpy as np

from concurrent.futures import ProcessPoolExecutor
from typing import Collection, Dict, List, Optional, Sequence

import genopt
from genopt import GeneticOptimizer
from genopt.benchmark.catalog import suite_problems
from genopt.benchmark.problem import Problem

SEEDS = {'quick': range(3), 'full': range(10)}
ANYTIME_FRACTIONS = (0.1, 0.25, 0.5)  # Of the budget. The last checkpoint is the end of the run.
METRICS = ('final', 'anytime', 'random_search')
SEED_METRICS = ('final', 'random_search')  # Kept per seed (digits) so the report can bootstrap confidence intervals.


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
    results = optimizer.optimize(tracked, problem.direction, max_evaluations=problem.budget)
    if problem.is_multi_objective:
        returned = results.pareto_front_dataframe[results.score_names].to_numpy()
    else:
        returned = [results.best_score]
    checkpoints = [max(1, round(fraction * problem.budget)) for fraction in ANYTIME_FRACTIONS]
    # The last generation may overshoot the budget: the 100 % checkpoint covers every evaluation, like `final`.
    checkpoints.append(len(tracked.values))
    qualities = [problem.quality(tracked.values[:count]) for count in checkpoints]
    return {'final': problem.quality(returned), 'anytime': _mean(qualities)}


def run_random_search(problem: Problem, seed: int) -> float:
    """Quality after `budget` uniformly random points: the reference every optimizer has to beat."""
    values = problem.random_values(problem.budget, np.random.default_rng(seed))
    return problem.quality(values)


def run_one(problem: Problem, seed: int) -> Dict[str, float]:
    qualities = run_genopt(problem, seed)
    qualities['random_search'] = run_random_search(problem, seed)
    return qualities


def run(suite: str = 'full', jobs: int = 1, problems: Optional[Sequence[Problem]] = None,
        seeds: Optional[Sequence[int]] = None) -> dict:
    """
    Runs every problem with every seed (in `jobs` processes) and returns the scores of the problems, of the categories
    and of the suite. `problems` and `seeds` default to the ones of the suite (a problem may limit them with
    `seeds`). The result is deterministic.
    """
    problems = suite_problems(suite) if problems is None else list(problems)
    task_problems = []
    task_seeds = []
    for problem in problems:
        problem_seeds = SEEDS[suite][:problem.seeds] if seeds is None else seeds
        for seed in problem_seeds:
            task_problems.append(problem)
            task_seeds.append(seed)
    if jobs == 1:
        runs = list(map(run_one, task_problems, task_seeds))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            runs = list(executor.map(run_one, task_problems, task_seeds))

    runs_by_problem: Dict[str, List[dict]] = {problem.name: [] for problem in problems}
    for problem, qualities in zip(task_problems, runs):
        runs_by_problem[problem.name].append(qualities)
    results = {problem.name: _problem_result(problem, runs_by_problem[problem.name]) for problem in problems}
    return {'version': genopt.__version__, 'suite': suite, 'problems': results, **_aggregate(results)}


def _problem_result(problem: Problem, runs: List[dict]) -> dict:
    result = {'category': problem.category, **_mean_metrics(runs)}
    result['seeds'] = {}
    for metric in SEED_METRICS:
        result['seeds'][metric] = [qualities[metric] for qualities in runs]
    return result


def _mean(values: List[float]) -> float:
    return float(np.mean(values))


def _mean_metrics(rows: Collection[dict]) -> Dict[str, float]:
    means = {}
    for metric in METRICS:
        means[metric] = _mean([row[metric] for row in rows])
    return means


def _aggregate(problems: Dict[str, dict]) -> dict:
    """Category means of every metric; the suite score is the mean of the category means of the final quality."""
    categories: Dict[str, List[dict]] = {}
    for result in problems.values():
        categories.setdefault(result['category'], []).append(result)
    category_means = {category: _mean_metrics(rows) for category, rows in categories.items()}
    suite = _mean_metrics(category_means.values())
    return {'categories': category_means, 'score': suite['final'], 'anytime_score': suite['anytime'],
            'random_search_score': suite['random_search']}
