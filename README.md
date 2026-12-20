![Genopt](https://raw.githubusercontent.com/unaiLopez/genopt/master/docs/images/darwin.jpg)

# Genopt: optimization with genetic algorithms

[![CI/CD](https://github.com/unaiLopez/genopt/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/unaiLopez/genopt/actions/workflows/ci-cd.yml)
[![Python](https://img.shields.io/pypi/pyversions/genopt.svg)](https://pypi.python.org/pypi/genopt)
[![pypi](https://img.shields.io/pypi/v/genopt.svg)](https://pypi.python.org/pypi/genopt)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

Genopt finds the best inputs for any function you can write in Python: model hyperparameters, feature subsets,
equation variables, designs... You describe what can change and what to optimize, genopt evolves the solutions.

- **Any objective**: no gradients or special structure needed, just a Python function that returns a score.
- **Any search space**: integers, floats and categories, or explicit lists of values of any type.
- **Multi-objective**: optimize competing goals at once and get the whole [Pareto front](docs/guides/multi-objective.md) of
  best trade-offs, plus the best compromise for your priorities.
- **Strong float and integer search**: simulated binary crossover and polynomial mutation in a normalized space, with
  log-scale params (`Parameters.suggest_float(1e-5, 1, log=True)`) for learning rates and similar.
- **No wasted evaluations**: a bounded cache never evaluates the same solution twice, elites are not re-evaluated and
  `optimize(..., max_evaluations=...)` stops at an exact budget (`cache_size=0` for noisy objectives).
- **Practical**: parallel evaluation, reproducible runs (own random generator, the global one is never touched) and stop
  criteria by generations, evaluations, time or score.
- **Safe for long runs**: every structure that grows with the run (cache, history, genealogy, archive) is bounded.
- **Benchmark-driven**: 103 reproducible problems score accuracy from 0 to 100 and measure speed; CI rejects any change that makes genopt worse.
- **Results as dataframes**: the best solution, its evolution and the last population, ready to analyze.

## Installation

```bash
pip install genopt
pip install "genopt[plot]"   # optional: interactive figures (plotly)
```

## Quickstart

```python
from genopt import GeneticOptimizer
from genopt.parameters import Parameters

# 1. What can change: the search space.
params = {
    'x': Parameters.suggest_float(-10, 10),
    'y': Parameters.suggest_int(-10, 10),
    'kernel': Parameters.suggest_categorical(['linear', 'poly', 'rbf']),
}

# 2. What to optimize: a function that receives the params and returns a score.
def objective(individual):
    penalty = 0 if individual['kernel'] == 'rbf' else 5
    return (individual['x'] - 3) ** 2 + (individual['y'] + 2) ** 2 + penalty

# 3. Evolve the solutions.
if __name__ == '__main__':
    optimizer = GeneticOptimizer(params=params, num_population=50, random_state=42)
    results = optimizer.optimize(objective=objective, direction='minimize', num_generations=30)

    print(results.best_score)       # 4.03e-06 (the optimum is 0)
    print(results.best_individual)  # {'x': 2.9979..., 'y': -2, 'kernel': 'rbf'}
```

The search space can also be a list of values per param, of any type:

```python
params = {
    'max_depth': [None, 3, 5, 10],
    'criterion': ['gini', 'entropy'],
}
```

## Results

```python
results.best_score                              # best score found
results.best_individual                         # params of the best solution
results.execution_time                          # '0 hours 00 minutes 00.015321 seconds'
results.best_per_generation_dataframe           # best solution of every generation, from best to worst
results.last_generation_individuals_dataframe   # last population, from best to worst
results.pareto_front_dataframe                  # multi-objective only: every best trade-off found
```

## Multi-objective optimization

Return one score per objective and pass one direction per objective:

```python
def objective(individual):
    accuracy, number_of_features = evaluate(individual)
    return accuracy, number_of_features

results = optimizer.optimize(
    objective=objective,
    direction=['maximize', 'minimize'],
    weights=[0.8, 0.2],          # priorities used to pick the best compromise of the Pareto front
    score_names=['accuracy', 'number_of_features'],
    num_generations=30,
)
```

Genopt ranks solutions by Pareto dominance (as in NSGA-II), so the scale of each objective does not matter and the
whole front is explored, concave parts included. Each figure below is an interactive plotly chart (colour: generation where each solution was found):

![Pareto fronts found by genopt](https://raw.githubusercontent.com/unaiLopez/genopt/master/docs/images/pareto_fronts.png)

## Visualization

`Visualizer(results)` draws the convergence, the Pareto front, the params of the best solution and an animated
evolution tree, and writes everything into one self-contained HTML report ([guide](docs/guides/visualization.md)):

```python
from genopt.visualization import Visualizer

Visualizer(results).report('report.html')
```

![Evolution tree of the best solution](https://raw.githubusercontent.com/unaiLopez/genopt/master/docs/images/evolution_tree.png)

## Benchmark

`python -m genopt.benchmark` runs the default optimizer on 103 problems (unimodal, multimodal, low-dimensional, integer,
mixed, combinatorial, log-scale, multi-objective and up to 1 000 dimensions) and gives a **score from 0 to 100**: 0 is no
better than a random point, every $+12.5$ points is an error $10\times$ smaller and 100 is solved. The committed baseline of this version:

![genopt benchmark score per category](https://raw.githubusercontent.com/unaiLopez/genopt/master/docs/images/benchmark.png)

**Suite score: 45.1 / 100** (95 % interval over the seeds [44.0, 46.3]; random search with the same budget: 17.3).

| Category | genopt score [95 % CI] | Random search |
|---|---:|---:|
| unimodal | 67.2 [66.6, 67.8] | 40.7 |
| combinatorial | 63.3 [58.1, 68.5] | 6.7 |
| mixed | 62.5 [55.6, 70.3] | 19.5 |
| low-dimensional | 52.3 [50.8, 53.7] | 30.8 |
| log-scale | 51.6 [49.5, 53.8] | 20.1 |
| integer | 48.0 [42.9, 52.1] | 19.4 |
| multimodal | 28.7 [28.0, 29.5] | 12.2 |
| multi-objective | 22.5 [22.2, 22.9] | 4.6 |
| high-dimensional | 10.3 [8.5, 12.0] | 1.9 |

Before the operator and evaluation improvements of this release, the first baseline scored 36.5 on 82 problems
(per category: unimodal 53.9, multimodal 21.9, low-dimensional 41.0, integer 37.0, mixed 35.8, combinatorial 50.4,
multi-objective 16.0; log-scale and high-dimensional did not exist). Some categories gained problems since, so the
comparison is approximate.

### Speed

genopt also tracks how much time it spends itself per evaluation (excluding your objective): about $76\ \mu\text{s}$, i.e. 8 % on top of an objective that takes $1\ \text{ms}$.

![genopt overhead per evaluation](https://raw.githubusercontent.com/unaiLopez/genopt/master/docs/images/benchmark_speed.png)

Details, speed measurements and the full per-problem table: [benchmark](docs/benchmark/index.md) and
[latest results](docs/benchmark/results.md).

## Documentation

Online: <https://unailopez.github.io/genopt/>.

- [Getting started](docs/getting-started.md): search spaces, objectives, stop criteria, parallelism and results.
- [How it works](docs/guides/how-it-works.md): the genetic algorithm, selection, crossover and mutation.
- [Multi-objective optimization](docs/guides/multi-objective.md): Pareto fronts and the best compromise.
- [Visualization](docs/guides/visualization.md): interactive figures and the HTML report.
- [API reference](docs/reference/api.md): every argument and result.
- [Benchmark](docs/benchmark/index.md): 103 reproducible problems that measure every change (`python -m genopt.benchmark`).

## Examples

Six notebooks, from a first run to real use cases. They use synthetic data only and are saved with their outputs,
so you can read them on GitHub without running anything.

| Notebook | You will learn |
|---|---|
| [1. Your first optimization](examples/01_first_optimization.ipynb) | Search space, objective, stop criteria, results and the convergence plot. |
| [2. Search spaces](examples/02_search_spaces.ipynb) | Floats, integers, categories, log scale, fixed lists and constraints. |
| [3. Multi-objective optimization](examples/03_multi_objective.ipynb) | Pareto fronts and choosing the best compromise with weights. |
| [4. Hyperparameter tuning](examples/04_hyperparameter_tuning.ipynb) | Tuning a scikit-learn model with cross-validation and a budget of evaluations. |
| [5. Feature selection](examples/05_feature_selection.ipynb) | Accuracy versus number of features, with binary genes. |
| [6. Combinatorial optimization](examples/06_knapsack.ipynb) | The knapsack problem, checked against the exact optimum. |

## Development

```bash
pip install -e ".[dev]"
python -m pytest tests          # or: sh tests/run_tests.sh
mkdocs serve                    # preview the documentation (pip install -e ".[docs]")
python scripts/make_figures.py   # regenerates the documentation figures (needs plotly and Node.js with Playwright)
python scripts/run_notebooks.py  # reruns the example notebooks and saves their outputs (see the script for its needs)
```

Every pull request is tested on Python 3.10 to 3.14. Merging to `master` publishes the new version to PyPI: see
[Releasing](docs/development/releasing.md).

## License

[MIT](LICENSE)
