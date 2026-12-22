# Getting started

## Search space

A dictionary with one entry per parameter, either **ranges**:

```python
from genopt import Parameters

params = {
    'learning_rate': Parameters.suggest_float(1e-5, 1.0, log=True),   # floats, log scale
    'num_leaves': Parameters.suggest_int(2, 256),                     # integers, both bounds included
    'objective': Parameters.suggest_categorical(['regression', 'huber']),
}
```

or **lists** of allowed values, of any type:

```python
params = {'max_depth': [None, 3, 5, 10], 'criterion': ['gini', 'entropy']}
```

Ranges and lists cannot be mixed. Use `log=True` (with `low > 0`) when the good values span orders of magnitude,
such as learning rates or regularization.

## Objective

A function that receives a solution, `{name: value}`, and returns a number. For several objectives it returns one
number per objective. `NaN` counts as the worst score.

```python
def objective(solution):
    model = HistGradientBoostingRegressor(**solution)
    return -cross_val_score(model, X, y, scoring='neg_mean_absolute_error').mean()
```

## Optimize

```python
from genopt import GeneticOptimizer

if __name__ == '__main__':
    optimizer = GeneticOptimizer(params, num_population=50, random_state=42)
    results = optimizer.optimize(objective, direction='minimize', max_evaluations=1000, n_jobs=-1)
```

- **Stop criteria** (at least one, the first met stops): `num_generations`, `max_evaluations`, `timeout` (seconds),
  `stop_score`.
- **Methods**: nothing to choose, genopt [learns during the run](guides/how-it-works.md#choosing-the-methods) which
  selection, crossover and mutation methods work best, and when a [local search](guides/how-it-works.md#exploration) helps.
- **Parallelism**: `n_jobs=-1` uses every core. On macOS and Windows the objective must be a module-level function
  and the run must start under `if __name__ == '__main__':`.
- **Cache**: a solution is evaluated once. For noisy objectives use `GeneticOptimizer(..., cache_size=0)`.
- **Reproducibility**: an integer `random_state` repeats the same run.
- **Logging**: `verbose=0` silent, `1` best solution per generation (default), `2` every step. The messages go to
  the `genopt` logger.

## Results

```python
results.best_score, results.best_individual   # the best solution
results.num_evaluations                       # calls to the objective
results.best_per_generation_dataframe         # best solution of each generation
results.history_dataframe                     # per generation: best score and population quantiles
results.top_solutions_dataframe               # single objective: the best distinct solutions
results.genealogy.ancestors(results.best_id)  # lineage of the best solution
```

Tables have a `generation` column, one column per score (name them with `score_names`) and one per parameter.

![Best score per generation](images/convergence.png)

## Several objectives

```python
results = optimizer.optimize(
    objective,                                # returns (accuracy, number_of_features)
    direction=['maximize', 'minimize'],
    weights=[0.8, 0.2],                       # priorities for the best compromise (sum 1)
    score_names=['accuracy', 'n_features'],
    num_generations=30,
)
results.pareto_front_dataframe                # every best trade-off found
```

See [multi-objective optimization](guides/multi-objective.md).

## Upgrading from 0.13

The arguments are the same. The same `random_state` gives a different run, and `genealogy` has a new `origin`,
`'local search'`. The score improves, but genopt itself takes
[about 1.6 times longer per evaluation](benchmark/index.md#version-014-against-013).

## Upgrading from 0.12

- Remove `selection_type`, `crossover_type` and `mutation_type` from `GeneticOptimizer(...)`: they now raise
  `TypeError`. The other arguments are the same; pass them by name, because their positions have changed.
- The same `random_state` gives a different run than in 0.12.
- A generation can need fewer evaluations, because the children repeat known solutions more often. To compare runs, use
  `max_evaluations` instead of `num_generations`.
