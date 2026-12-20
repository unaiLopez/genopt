# Getting started

This guide walks through a complete optimization: define what can change, define what to optimize, run the
search and read the results.

## 1. Install

```bash
pip install genopt
```

## 2. Define the search space

The search space is a dictionary with one entry per param. There are two kinds of search spaces, and a search
space uses only one kind.

**Fixed search space**: a list (or numpy array) of the values each param can take. Values can have any type,
mixed types included.

```python
params = {
    'max_depth': [None, 3, 5, 10],
    'criterion': ['gini', 'entropy'],
    'min_samples_leaf': np.arange(1, 20),
}
```

**Flexible search space**: ranges created with `Parameters`.

```python
from genopt.parameters import Parameters

params = {
    'learning_rate': Parameters.suggest_float(0.0005, 0.1),            # any float in [low, high]
    'num_leaves': Parameters.suggest_int(2, 256),                      # any integer in [low, high]
    'objective': Parameters.suggest_categorical(['regression', 'huber']),  # one of the choices
}
```

Use `log=True` for values whose good range spans several orders of magnitude (learning rates, regularization,
number of trees): genopt then samples and mutates uniformly in log space instead of wasting most tries on the largest
decade. `low` must be greater than 0.

```python
params = {
    'learning_rate': Parameters.suggest_float(1e-6, 1.0, log=True),
    'n_estimators': Parameters.suggest_int(1, 1000, log=True),
}
```

## 3. Define the objective

The objective receives a dictionary with one value per param and returns a score. For several objectives, it
returns one score per objective (a tuple or a list).

```python
def objective(individual):
    model = LGBMRegressor(**individual)
    return -cross_val_score(model, X, y, scoring='neg_mean_absolute_error').mean()
```

## 4. Optimize

```python
from genopt import GeneticOptimizer

if __name__ == '__main__':
    optimizer = GeneticOptimizer(params=params, num_population=50, random_state=42)
    results = optimizer.optimize(objective=objective, direction='minimize', num_generations=30, n_jobs=-1)
```

- `direction` is `'minimize'` or `'maximize'`.
- At least one stop criterion is required: `num_generations`, `timeout` (seconds), `stop_score` and/or `max_evaluations` (calls to the objective; the `NO NEW SOLUTIONS TO EVALUATE` stop is a heuristic that can end a run early in small discrete
  spaces without random immigrants). The first one
  satisfied stops the optimization.
- `n_jobs=-1` evaluates individuals on every CPU core. The objective must then be defined at module level and the
  optimization started inside `if __name__ == '__main__':`. On Linux the processes are forked, so lambdas and closures
  work too; on macOS and Windows the objective is pickled, so it must be a module-level function.
- The objective is called once per distinct genome (elite individuals are never re-evaluated). If your objective is
  noisy, create the optimizer with `cache_size=0` so repeated genomes are measured again. See
  [Evaluation](guides/how-it-works.md#evaluation).
- `random_state` makes the optimization reproducible.

## 5. Read the results

```python
results.best_score                              # best score found
results.best_individual                         # its params, e.g. {'learning_rate': 0.04, 'num_leaves': 104, ...}
results.execution_time                          # e.g. '0 hours 01 minutes 12.304512 seconds'
results.best_per_generation_dataframe           # best solution of every generation, from best to worst
results.last_generation_individuals_dataframe   # every individual of the last generation, from best to worst
```

Every dataframe has a `generation` column, one column per score and one column per param. Give the scores a
meaningful name with `score_names`, e.g. `score_names='mae'`.

![Best score per generation](images/convergence.png)

*A typical run: the best score improves quickly in the first generations and then refines. Generated with
[`scripts/make_figures.py`](https://github.com/unaiLopez/genopt/blob/master/scripts/make_figures.py).*

## 6. Optimize several objectives

Pass one direction per objective. The result is the set of best trade-offs, the
[Pareto front](guides/multi-objective.md), plus the best compromise according to `weights`.

```python
def objective(individual):
    accuracy, number_of_features = evaluate(individual)
    return accuracy, number_of_features

results = optimizer.optimize(
    objective=objective,
    direction=['maximize', 'minimize'],
    weights=[0.8, 0.2],                       # what the best compromise favors (they must sum up to 1)
    score_names=['accuracy', 'number_of_features'],
    num_generations=30,
)
results.pareto_front_dataframe                # every best trade-off found
```

## Reading the results

```python
results.best_score, results.best_individual   # the best solution
results.history_dataframe                     # per generation: best score and population min/q25/median/q75/max
results.top_solutions_dataframe               # single objective: the best distinct solutions ever evaluated
results.num_evaluations                       # calls made to the objective
results.direction, results.score_names        # what was optimized
results.genealogy.ancestors(results.best_id)  # the lineage of the best solution, oldest ancestor first
```

Each node of the lineage has `id`, `parents`, `generation`, `origin`, `genes` and `fitness`; `origin` is `'random'`,
`'crossover'` or `'mutation'`.

`history_dataframe` has the columns `generation`, `num_evaluations`, one column per score (the best so far) and
`<score>_min`, `_q25`, `_median`, `_q75`, `_max` for the population of each generation. Every table is bounded, so
very long runs never exhaust the memory (see [Long runs and memory](guides/how-it-works.md#long-runs-and-memory)).

## Logging

With `verbose=1` (default) genopt logs the best solution of every generation, `verbose=2` also logs every step and
`verbose=0` is silent. Messages go to the `genopt` logger, so they can also be configured with Python's `logging`:

```python
import logging
logging.getLogger('genopt').setLevel(logging.WARNING)
```

## Next steps

- [How it works](guides/how-it-works.md): the genetic algorithm and its operators.
- [Multi-objective optimization](guides/multi-objective.md): Pareto fronts and how the best compromise is chosen.
- [API reference](reference/api.md): every argument and result.
- [Example notebooks](https://github.com/unaiLopez/genopt/tree/master/examples): a first optimization, search spaces,
  multi-objective optimization, hyperparameter tuning, feature selection and the knapsack problem.
