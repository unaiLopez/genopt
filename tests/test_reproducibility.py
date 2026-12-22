"""
Fingerprints of reference runs: a refactor that must not change any result keeps every fingerprint.
After a deliberate change of behaviour, regenerate them with `python -m tests.test_reproducibility --update`.
"""
import hashlib
import json
import math
import numbers
import pickle
import sys

from pathlib import Path

import pytest

from genopt import GeneticOptimizer
from genopt.parameters import Parameters

GOLDEN = Path(__file__).parent / 'data' / 'golden_runs.json'
MAX_EVALUATIONS = 2000


def _floats(dims, log=False):
    low = 1e-3 if log else -5.0
    return {f'x{i}': Parameters.suggest_float(low, 5.0, log=log) for i in range(dims)}


MIXED = {'x': Parameters.suggest_float(-5.0, 5.0), 'n': Parameters.suggest_int(-10, 10),
         'c': Parameters.suggest_categorical(['a', 'bb', 'ccc'])}

LETTERS = Parameters.suggest_categorical(['a', 'bb', 'ccc', 'dddd'])

# name -> (params, optimizer arguments, direction)
CONFIGURATIONS = {
    'float': (_floats(10), {}, 'minimize'),
    'one-param': (_floats(1), {}, 'minimize'),
    'int-log': ({f'n{i}': Parameters.suggest_int(1, 1000, log=True) for i in range(5)}, {}, 'minimize'),
    'float-log': (_floats(3, log=True), {}, 'minimize'),
    'categorical': (dict.fromkeys(['c0', 'c1', 'c2', 'c3', 'c4', 'c5'], LETTERS), {}, 'maximize'),
    'list-equal-values': ({f'b{i}': [0, False, 0.0] for i in range(3)}, {}, 'minimize'),
    'list-duplicates': ({f'b{i}': [1, 1, 2] for i in range(3)}, {}, 'minimize'),
    'mixed': (MIXED, {}, 'minimize'),
    'small-tournament-many-mutations': (_floats(5), {'tournament_size': 2, 'prob_mutation': 0.5}, 'minimize'),
    'two-objectives': (_floats(5), {}, ['minimize', 'minimize']),
    'three-objectives': (_floats(5), {}, ['minimize', 'maximize', 'minimize']),
    'no-cache': (_floats(5), {'cache_size': 0}, 'minimize'),
}


def _number(value) -> float:
    return float(value) if isinstance(value, numbers.Number) else float(len(str(value)))


# math.fsum is correctly rounded on every Python version (sum of floats changed in Python 3.12).
def _objective(genes: dict) -> float:
    return math.fsum((_number(value) - 1.0) ** 2 for value in genes.values())


def _objectives(genes: dict) -> tuple:
    values = [_number(value) for value in genes.values()]
    squares = math.fsum(value ** 2 for value in values)
    shifted_squares = math.fsum((value - 2.0) ** 2 for value in values)
    absolutes = math.fsum(abs(value) for value in values)
    return squares, shifted_squares, absolutes


def run(name: str, n_jobs: int = 1):
    params, arguments, direction = CONFIGURATIONS[name]
    if isinstance(direction, list):
        objective = lambda genes: _objectives(genes)[:len(direction)]
    else:
        objective = _objective
    optimizer = GeneticOptimizer(params, verbose=0, random_state=0, **arguments)
    return optimizer.optimize(objective, direction, max_evaluations=MAX_EVALUATIONS, n_jobs=n_jobs)


def _normalized(value):
    """Plain Python values, so NumPy 1 and NumPy 2 (whose scalars print differently) give the same text."""
    if isinstance(value, dict):
        return {str(key): _normalized(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalized(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return repr(float(value))
    return repr(value)


def _table_values(table) -> dict:
    return {'columns': list(table.columns), 'index': list(table.index), 'data': table.values.tolist()}


def fingerprint(results) -> str:
    """SHA-256 of everything a run returns: scores, tables and the lineage of the best solution."""
    tables = [results.history_dataframe, results.top_solutions_dataframe, results.last_generation_individuals_dataframe,
              results.pareto_front_dataframe, results.best_per_generation_dataframe]
    lineage = [(node.id, node.parents, node.generation, node.origin, node.fitness, node.genes)
               for node in results.genealogy.ancestors(results.best_id)]
    content = {'best_score': results.best_score, 'best_individual': results.best_individual,
               'num_evaluations': results.num_evaluations, 'lineage': lineage,
               'tables': [_table_values(table) for table in tables]}
    return hashlib.sha256(json.dumps(_normalized(content), sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize('name', sorted(CONFIGURATIONS))
def test_runs_match_golden_fingerprints(name):
    golden = json.loads(GOLDEN.read_text())
    assert fingerprint(run(name)) == golden[name]


@pytest.mark.parametrize('name', ['mixed', 'list-equal-values'])
def test_parallel_run_matches_sequential(name):
    assert fingerprint(run(name, n_jobs=2)) == fingerprint(run(name))


@pytest.mark.parametrize('name', ['mixed', 'two-objectives'])
def test_results_pickle_round_trip(name):
    results = run(name)
    assert fingerprint(pickle.loads(pickle.dumps(results))) == fingerprint(results)


if __name__ == '__main__' and sys.argv[1:] == ['--update']:
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps({name: fingerprint(run(name)) for name in sorted(CONFIGURATIONS)}, indent=2) + '\n')
    print(f'Wrote {len(CONFIGURATIONS)} fingerprints to {GOLDEN}')
