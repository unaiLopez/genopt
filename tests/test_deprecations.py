import subprocess
import sys

import pytest

from genopt import GeneticOptimizer, Parameters

PARAMS = {'x': Parameters.suggest_float(-5, 5), 'y': Parameters.suggest_int(-5, 5)}


def objective(p):
    return (p['x'] - 1) ** 2 + p['y'] ** 2


def run(optimizer):
    return optimizer.optimize(objective, 'minimize', num_generations=5)


def test_genetic_optimizer_is_exported():
    from genopt.optimizer import GeneticOptimizer as FromModule

    assert GeneticOptimizer is FromModule


@pytest.mark.parametrize('import_path', ['module', 'package'])
def test_environment_still_works_and_warns(import_path):
    if import_path == 'module':
        from genopt.environment import Environment
    else:
        from genopt import Environment

    with pytest.warns(DeprecationWarning, match='GeneticOptimizer'):
        environment = Environment(PARAMS, num_population=20, verbose=0, random_state=3)
    assert isinstance(environment, GeneticOptimizer)
    optimizer = GeneticOptimizer(PARAMS, num_population=20, verbose=0, random_state=3)
    # Seeds are not global: running both optimizers in turn gives the same score.
    assert run(environment).best_score == run(optimizer).best_score


def test_importing_genopt_does_not_warn():
    code = 'import warnings; warnings.simplefilter("error"); import genopt; from genopt import GeneticOptimizer'
    subprocess.run([sys.executable, '-c', code], check=True)


def test_unknown_attribute_raises_attribute_error():
    import genopt

    with pytest.raises(AttributeError):
        genopt.does_not_exist
