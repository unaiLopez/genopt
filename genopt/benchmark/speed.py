"""
Speed of the optimizer itself: the time genopt spends per evaluation excluding the objective (the user's cost), and
the peak memory of a run.

Wall times differ between machines, so every number is also given relative to a calibration workload timed on the
same machine at the same moment. Timing follows `timeit` practice: sequential runs, best of several repeats.
"""
import math
import time
import tracemalloc

import numpy as np

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Union

from genopt import GeneticOptimizer
from genopt.parameters import Parameters

MAX_EVALUATIONS = 10_000
CALIBRATION_REPEATS = 5


@dataclass(frozen=True)
class SpeedCase:
    name: str
    params: dict
    direction: Union[str, List[str]]
    objective: Callable
    max_evaluations: Optional[int] = None  # None: the `max_evaluations` given to `measure`.
    description: str = ''  # Plain-language label used by the charts.
    num_population: int = 100


def _total(genes: dict) -> float:
    numbers = [value if isinstance(value, (int, float)) else len(str(value)) for value in genes.values()]
    return float(sum(numbers))


def _sum_of_squares(genes: dict) -> float:
    return float(sum(value ** 2 for value in genes.values()))


def _float_params(dims: int) -> dict:
    return {f'x{i}': Parameters.suggest_float(-5.0, 5.0) for i in range(dims)}


def _mixed_params() -> dict:
    params = _float_params(5)
    params.update({f'n{i}': Parameters.suggest_int(-10, 10) for i in range(5)})
    params.update({f'c{i}': Parameters.suggest_categorical(['a', 'bb', 'ccc']) for i in range(5)})
    return params


def _two_objectives(genes: dict) -> List[float]:
    return [_sum_of_squares(genes), _total(genes)]


def _three_objectives(genes: dict) -> List[float]:
    return [_sum_of_squares(genes), _total(genes), -_total(genes)]


SPEED_CASES = [
    SpeedCase('float-10d', _float_params(10), 'minimize', _sum_of_squares, description='10 float params'),
    SpeedCase('float-30d', _float_params(30), 'minimize', _sum_of_squares, description='30 float params'),
    SpeedCase('float-1000d', _float_params(1000), 'minimize', _sum_of_squares, max_evaluations=2_000,
              description='1 000 float params'),
    SpeedCase('fixed-lists-50', {f'b{i}': [0, 1] for i in range(50)}, 'maximize', _total,
              description='50 value-list params'),
    SpeedCase('mixed', _mixed_params(), 'minimize', _total, description='mixed floats, integers and categories'),
    SpeedCase('multi-objective-2', _float_params(10), ['minimize'] * 2, _two_objectives, description='2 objectives'),
    SpeedCase('multi-objective-3', _float_params(10), ['minimize'] * 3, _three_objectives, description='3 objectives'),
    SpeedCase('float-10000d', _float_params(10_000), 'minimize', _sum_of_squares, max_evaluations=1_000,
              description='10 000 float params'),
    # A small population makes tens of thousands of generations, past the history size (memory.HISTORY_SIZE).
    SpeedCase('long-run', _float_params(10), 'minimize', _sum_of_squares, max_evaluations=200_000, num_population=10,
              description='population of 10, 200 000 evaluations'),
]


def calibration_seconds() -> float:
    """Best of 5 runs of a fixed pure Python + numpy workload (about 50 ms): the unit the speed is expressed in."""
    rng = np.random.default_rng(0)
    data = rng.random((1000, 50))

    def workload() -> None:
        total = 0.0
        for i in range(500_000):
            total += (i * 31 % 17) ** 0.5
        for row in data:
            np.sort(row) @ row
        sorted(rng.random(100_000).tolist())

    best = math.inf
    for _ in range(CALIBRATION_REPEATS):
        start = time.perf_counter()
        workload()
        best = min(best, time.perf_counter() - start)
    return best


class _TimedObjective:
    """Accumulates the time spent inside the objective."""

    def __init__(self, objective: Callable):
        self.objective = objective
        self.seconds = 0.0

    def __call__(self, genes: dict):
        start = time.perf_counter()
        value = self.objective(genes)
        self.seconds += time.perf_counter() - start
        return value


def run_case(case: SpeedCase, default_evaluations: int, objective: Callable):
    """One run of the case with seed 0; `default_evaluations` applies when the case has no budget of its own."""
    optimizer = GeneticOptimizer(case.params, num_population=case.num_population, verbose=0, random_state=0)
    return optimizer.optimize(objective, case.direction, max_evaluations=case.max_evaluations or default_evaluations)


def _overhead_us(case: SpeedCase, default_evaluations: int) -> float:
    """Microseconds per evaluation that genopt spends outside of the objective in one run."""
    timed = _TimedObjective(case.objective)
    start = time.perf_counter()
    results = run_case(case, default_evaluations, timed)
    wall = time.perf_counter() - start
    return (wall - timed.seconds) / results.num_evaluations * 1e6


def _peak_mb(case: SpeedCase, default_evaluations: int) -> float:
    """Peak memory allocated during one run, in MB (tracemalloc). A separate run: tracing slows the timed ones."""
    tracemalloc.start()
    try:
        run_case(case, default_evaluations, case.objective)
        _, peak = tracemalloc.get_traced_memory()
        return peak / 1e6
    finally:
        tracemalloc.stop()


def _geometric_mean(values: Sequence[float]) -> float:
    mean_log = sum(math.log(value) for value in values) / len(values)
    return math.exp(mean_log)


def measure(repeats: int = 3, cases: Optional[Sequence[SpeedCase]] = None,
            max_evaluations: int = MAX_EVALUATIONS) -> dict:
    """
    Overhead per evaluation of every case (best of `repeats`), in microseconds and `relative` to the calibration
    workload (overhead in microseconds divided by the calibration time in seconds), its peak memory `peak_mb`, plus
    the geometric means.
    """
    cases = SPEED_CASES if cases is None else cases
    calibration = calibration_seconds()
    per_case: Dict[str, Dict[str, float]] = {}
    for case in cases:
        overhead = min(_overhead_us(case, max_evaluations) for _ in range(repeats))
        per_case[case.name] = {'overhead_us': overhead, 'relative': overhead / calibration}
    for case in cases:  # Afterwards, so tracing the memory never touches the timings.
        per_case[case.name]['peak_mb'] = _peak_mb(case, max_evaluations)

    mean_overhead = _geometric_mean([row['overhead_us'] for row in per_case.values()])
    mean_peak = _geometric_mean([row['peak_mb'] for row in per_case.values()])
    return {'cases': per_case, 'overhead_us': mean_overhead, 'relative': mean_overhead / calibration,
            'calibration_seconds': calibration, 'peak_mb': mean_peak}
