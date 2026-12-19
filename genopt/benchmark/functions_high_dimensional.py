"""
Very high-dimensional problems (100, 300 and 1 000 dimensions): how the default optimizer scales. They use the same
functions and bounds as their low-dimensional versions, run with 3 seeds only (each run costs seconds) and belong to
the full suite only.
"""
from typing import List

from genopt.benchmark.functions_continuous import FUNCTIONS, shift_vector
from genopt.benchmark.functions_discrete import one_max
from genopt.benchmark.problem import Problem, VectorObjective, float_params, gene_names, list_params

DIMENSIONS = (100, 300, 1000)
FUNCTION_NAMES = ('sphere', 'ellipsoid', 'rosenbrock', 'rastrigin', 'ackley')
SEEDS = 3
BUDGET = 20_000


def high_dimensional_problems() -> List[Problem]:
    specs = [spec for spec in FUNCTIONS if spec.name in FUNCTION_NAMES]
    problems = []
    for spec in specs:
        for dims in DIMENSIONS:
            at_origin = spec.optimum_point is None
            shift = shift_vector(dims, spec.low, spec.high) if at_origin else None
            objective = VectorObjective(spec.function, dims, shift)
            point = shift if at_origin else spec.optimum_point(dims)
            problems.append(Problem(f'{spec.name}-{dims}d', 'high-dimensional', float_params(dims, spec.low, spec.high),
                                    objective, 'minimize', BUDGET, optimum=spec.optimum(dims),
                                    optimum_genes=objective.genes(point), seeds=SEEDS))
    for bits in DIMENSIONS:
        problems.append(Problem(f'onemax-{bits}-bits', 'high-dimensional', list_params(bits, [0, 1]),
                                VectorObjective(one_max, bits), 'maximize', BUDGET, optimum=float(bits),
                                optimum_genes=dict.fromkeys(gene_names(bits), 1), seeds=SEEDS))
    return problems
