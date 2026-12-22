"""
Very high-dimensional problems (100, 300 and 1 000 dimensions): how the default optimizer scales. They use the same
functions and bounds as their low-dimensional versions, run with 5 seeds (each run costs seconds) and belong to
the full suite only.
"""
from typing import List

from genopt.benchmark.functions_continuous import FUNCTIONS, continuous_problem
from genopt.benchmark.functions_discrete import one_max
from genopt.benchmark.problem import Problem, VectorObjective, gene_names, list_params

DIMENSIONS = (100, 300, 1000)
FUNCTION_NAMES = ('sphere', 'ellipsoid', 'rosenbrock', 'rastrigin', 'ackley')
SEEDS = 5
BUDGET = 20_000


def high_dimensional_problems() -> List[Problem]:
    specs = [spec for spec in FUNCTIONS if spec.name in FUNCTION_NAMES]
    problems = []
    for spec in specs:
        for dims in DIMENSIONS:
            problems.append(continuous_problem(spec, dims, 'high-dimensional', BUDGET, SEEDS))
    for bits in DIMENSIONS:
        all_ones = dict.fromkeys(gene_names(bits), 1)
        problems.append(Problem(f'onemax-{bits}-bits', 'high-dimensional', list_params(bits, [0, 1]),
                                VectorObjective(one_max, bits), 'maximize', BUDGET, optimum=float(bits),
                                optimum_genes=all_ones, seeds=SEEDS))
    return problems
