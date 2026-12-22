"""
Where genopt spends its time: the share of each optimizer stage in the overhead (time outside the objective) of the
speed cases of the benchmark.

    python scripts/profile_speed.py                  # every case
    python scripts/profile_speed.py float-10d mixed  # some cases
"""
import cProfile
import pstats
import sys

from pathlib import PurePath

from genopt.benchmark.speed import MAX_EVALUATIONS, SPEED_CASES, run_case

# (file, function) -> stage. Cumulative times: these functions do not call each other.
STAGES = {
    ('crossover.py', 'crossover'): 'crossover',
    ('mutation.py', 'mutate'): 'mutation',
    ('priors.py', 'choose'): 'method priors',
    ('breeding.py', 'learn'): 'method priors',
    ('exploration.py', 'random_individuals'): 'random individuals',
    ('local_search.py', 'bfgs'): 'local searches',
    ('local_search.py', 'ma_es'): 'local searches',
    ('selection.py', 'select'): 'selection',
    ('evaluation.py', 'evaluate'): 'evaluation (without the objective)',
    ('optimizer.py', '_sort'): 'sort / NSGA-II',
    ('pareto.py', 'update'): 'Pareto archive',
    ('pareto.py', 'best'): 'Pareto archive',
    ('history.py', 'record_generation'): 'history',
    ('memory.py', 'update'): 'top solutions',
    ('genealogy.py', 'prune'): 'genealogy',
    ('optimizer.py', '_register'): 'genealogy',
    ('results.py', 'build_results'): 'results tables',
    ('history.py', 'history_dataframe'): 'results tables',
}


class _Objective:
    """The case objective behind its own name, so the profile can subtract its cumulative time."""

    def __init__(self, objective):
        self.objective = objective

    def __call__(self, genes: dict):
        return self.objective(genes)


def stage_shares(case) -> dict:
    """Percentage of the overhead spent in each stage; 'other' is the rest of the optimization loop."""
    profile = cProfile.Profile()
    profile.enable()
    run_case(case, MAX_EVALUATIONS, _Objective(case.objective))
    profile.disable()
    stats = pstats.Stats(profile).stats
    cumulative = {}
    for (path, _, function), (_, _, _, seconds, _) in stats.items():
        key = (PurePath(path).name, function)
        cumulative[key] = cumulative.get(key, 0.0) + seconds
    objective = cumulative[('profile_speed.py', '__call__')]
    overhead = cumulative[('optimizer.py', 'optimize')] - objective
    shares = {}
    for key, stage in STAGES.items():
        shares[stage] = shares.get(stage, 0.0) + cumulative.get(key, 0.0)
    shares['evaluation (without the objective)'] -= objective
    shares['other'] = overhead - sum(shares.values())
    return {stage: 100 * seconds / overhead for stage, seconds in shares.items()}


def main(names) -> None:
    cases = [case for case in SPEED_CASES if not names or case.name in names]
    table = {case.name: stage_shares(case) for case in cases}
    totals = {}
    for shares in table.values():
        for stage, share in shares.items():
            totals[stage] = totals.get(stage, 0.0) + share
    stages = sorted(totals, key=totals.get, reverse=True)
    width = max(len(stage) for stage in stages)
    header = ''.join(f'{name:>20}' for name in table)
    print(f"{'stage':<{width}}{header}")
    for stage in stages:
        cells = ''.join(f'{shares[stage]:19.1f}%' for shares in table.values())
        print(f'{stage:<{width}}{cells}')


if __name__ == '__main__':
    main(sys.argv[1:])
