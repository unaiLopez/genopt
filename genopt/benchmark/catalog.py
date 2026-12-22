"""The benchmark problems and the suites (subsets) used to run them."""
from functools import lru_cache
from typing import List, Tuple

from genopt.benchmark.functions_classic import classic_problems
from genopt.benchmark.functions_continuous import continuous_problems
from genopt.benchmark.functions_discrete import combinatorial_problems, integer_problems, mixed_problems
from genopt.benchmark.functions_high_dimensional import high_dimensional_problems
from genopt.benchmark.functions_log_scale import log_scale_problems
from genopt.benchmark.functions_multi_objective import multi_objective_problems
from genopt.benchmark.problem import Problem

QUICK_MAX_DIMENSIONS = 10
SUITES = ('quick', 'full')


@lru_cache(maxsize=None)
def all_problems() -> Tuple[Problem, ...]:
    problems = (continuous_problems() + classic_problems() + integer_problems() + mixed_problems()
                + combinatorial_problems() + multi_objective_problems() + high_dimensional_problems()
                + log_scale_problems())
    names = [problem.name for problem in problems]
    assert len(set(names)) == len(names), 'Problem names must be unique.'
    return tuple(problems)


def suite_problems(suite: str) -> List[Problem]:
    """'full' is every problem; 'quick' the ones with at most 10 dimensions (so no high-dimensional problem)."""
    if suite not in SUITES:
        raise ValueError(f'suite must be one of {SUITES}. Got {suite!r}.')
    if suite == 'full':
        return list(all_problems())
    return [problem for problem in all_problems() if problem.dims <= QUICK_MAX_DIMENSIONS]
