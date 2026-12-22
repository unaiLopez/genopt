![Genopt](https://raw.githubusercontent.com/unaiLopez/genopt/master/docs/images/darwin.jpg)

# Genopt: optimization with genetic algorithms

[![CI/CD](https://github.com/unaiLopez/genopt/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/unaiLopez/genopt/actions/workflows/ci-cd.yml)
[![Python](https://img.shields.io/pypi/pyversions/genopt.svg)](https://pypi.python.org/pypi/genopt)
[![pypi](https://img.shields.io/pypi/v/genopt.svg)](https://pypi.python.org/pypi/genopt)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

Genopt finds the best inputs for any Python function: hyperparameters, feature subsets, designs, equation
variables. You describe what can change and what to optimize; genopt evolves the solutions.

- **Any objective**: a Python function that returns a score. No gradients needed.
- **Any search space**: floats, integers (both optionally in log scale), categories or lists of values.
- **Nothing to choose**: genopt [learns during the run](docs/guides/learning.md#priors-learning-which-method-works) which selection,
  crossover and mutation methods work best.
- **Precise**: [local searches](docs/guides/learning.md#local-search-fine-tuning-the-numbers) (BFGS and MA-ES) fine-tune the numbers of the best
  solutions, within the same budget.
- **Several objectives**: the whole [Pareto front](docs/guides/multi-objective.md) of best trade-offs.
- **Efficient**: the same solution is never evaluated twice, runs are reproducible and parallel, memory is bounded.
- **Measured**: a [benchmark](docs/benchmark/index.md) of 103 problems runs in CI and blocks any regression.

## Installation

```bash
pip install genopt
pip install "genopt[plot]"   # optional: interactive figures
```

## Quickstart

```python
from genopt import GeneticOptimizer, Parameters

# 1. What can change.
params = {
    'x': Parameters.suggest_float(-10, 10),
    'y': Parameters.suggest_int(-10, 10),
    'kernel': Parameters.suggest_categorical(['linear', 'poly', 'rbf']),
}

# 2. What to optimize.
def objective(solution):
    penalty = 0 if solution['kernel'] == 'rbf' else 5
    return (solution['x'] - 3) ** 2 + (solution['y'] + 2) ** 2 + penalty

# 3. Optimize.
if __name__ == '__main__':
    optimizer = GeneticOptimizer(params, num_population=50, random_state=42)
    results = optimizer.optimize(objective, direction='minimize', num_generations=30)

    print(results.best_score)       # 0.0 (the optimum)
    print(results.best_individual)  # {'x': 3.0, 'y': -2, 'kernel': 'rbf'}
```

`results` also holds pandas tables: the best solution of each generation, the last population and, with several
objectives, the Pareto front. For several objectives, return one score per objective and pass one direction per
objective, e.g. `direction=['maximize', 'minimize']`.

## Visualization

```python
from genopt.visualization import Visualizer

Visualizer(results).report('report.html')   # convergence, Pareto front, parameters, evolution tree
```

![Evolution tree of the best solution](https://raw.githubusercontent.com/unaiLopez/genopt/master/docs/images/evolution_tree.png)

## Examples

Notebooks saved with their outputs, using synthetic or built-in data:

| Notebook | Shows |
|---|---|
| [1. First optimization](examples/01_first_optimization.ipynb) | Search space, objective, stop criteria, results. |
| [2. Search spaces](examples/02_search_spaces.ipynb) | Types, log scale, lists and constraints. |
| [3. Multi-objective](examples/03_multi_objective.ipynb) | Pareto front and the best compromise. |
| [4. Hyperparameter tuning](examples/04_hyperparameter_tuning.ipynb) | A scikit-learn model with a budget of trainings. |
| [5. Feature selection](examples/05_feature_selection.ipynb) | Accuracy versus number of features. |
| [6. Knapsack](examples/06_knapsack.ipynb) | A combinatorial problem against its exact optimum. |
| [7. Neural network](examples/07_neural_network.ipynb) | Train the weights of a small network for handwritten digits, without backpropagation. |

## Benchmark

### Accuracy

`python -m genopt.benchmark` scores the default optimizer on 103 problems from 0 (a random point) to 100
(solved); each $+12.5$ points means $10\times$ less error. This version scores **73.6** (95 % interval [72.1, 75.1]),
against 17.3 for random search with the same budget and
[65.6 for version 0.13](docs/benchmark/index.md#version-014-against-013).

![genopt benchmark score per category](https://raw.githubusercontent.com/unaiLopez/genopt/master/docs/images/benchmark.png)

### Speed

Time genopt adds to each evaluation, without your objective: about 30 µs with 10 parameters, 66 µs on average (geometric
mean of nine cases).

![genopt overhead per evaluation](https://raw.githubusercontent.com/unaiLopez/genopt/master/docs/images/benchmark_speed.png)

Method, memory and per-problem results: [benchmark](docs/benchmark/index.md).

## Documentation

<https://unailopez.github.io/genopt/>: [getting started](docs/getting-started.md),
[how it works](docs/guides/how-it-works.md),
[priors and local search, explained](docs/guides/learning.md), [multi-objective](docs/guides/multi-objective.md),
[visualization](docs/guides/visualization.md) and the [API reference](docs/reference/api.md).

## Development

```bash
pip install -e ".[dev]"
python -m pytest tests
mkdocs serve                     # documentation preview (pip install -e ".[docs]")
python scripts/make_figures.py   # documentation figures
python scripts/run_notebooks.py  # rerun the example notebooks
```

CI tests Python 3.10 to 3.14. Publishing to PyPI on merge is paused for now ([releasing](docs/development/releasing.md)).

## License

[MIT](LICENSE)
