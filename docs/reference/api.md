# API reference

## Migrating from `Environment`

`Environment` was renamed to `GeneticOptimizer` in 0.11.0. The old name still works (`from genopt import Environment`
and `from genopt.environment import Environment`) but emits a `DeprecationWarning` and will be removed in 1.0.0.
Replace it with `from genopt import GeneticOptimizer`; arguments and behaviour are identical.

## `GeneticOptimizer`

```python
from genopt import GeneticOptimizer

GeneticOptimizer(params, num_population=100, selection_rate=0.5, selection_type='roulette', tournament_size=5,
                 crossover_type='sbx', mutation_type='single-gene', prob_mutation=0.1, elite_rate=0.1,
                 verbose=1, random_state=None)
```

| Argument | Default | Description |
|---|---|---|
| `params` | required | Search space: `{name: list of values}` or `{name: Parameters value}`. See [Getting started](../getting-started.md#2-define-the-search-space). |
| `num_population` | `100` | Number of individuals per generation. |
| `selection_rate` | `0.5` | Share of the non elite population replaced by children, between 0 and 1. |
| `selection_type` | `'roulette'` | `'roulette'`, `'tournament'` or `'ranking'`. See [Selection](../guides/how-it-works.md#selection). |
| `tournament_size` | `5` | Contestants per tournament (at least 2). Only for `'tournament'`. |
| `crossover_type` | `'sbx'` | `'sbx'`, `'one-point'`, `'two-point'`, `'three-point'` or `'uniform'`. See [Crossover](../guides/how-it-works.md#crossover). |
| `mutation_type` | `'single-gene'` | `'single-gene'` or `'multiple-genes'`. See [Mutation](../guides/how-it-works.md#mutation). |
| `prob_mutation` | `0.1` | Probability that a child mutates, between 0 and 1. |
| `elite_rate` | `0.1` | Share of the best individuals that survive unchanged, between 0 and 1. |
| `verbose` | `1` | `0` silent, `1` logs the best solution of every generation, `2` also logs every step. |
| `cache_size` | `100_000` | Keyword only. Number of evaluated genomes remembered so the objective is never called twice for the same genome. `0` disables the cache (use it for noisy objectives). See [Evaluation](../guides/how-it-works.md#evaluation). |
| `random_state` | `None` | Integer seed (every `optimize()` call is reproducible) or a `numpy.random.Generator` (used as is, so successive calls differ). Never touches the global random state of Python or NumPy. |

Invalid arguments raise a `ValueError`.

### `GeneticOptimizer.optimize`

```python
optimizer.optimize(objective, direction, weights=None, score_names=None, num_generations=None, timeout=None,
                   stop_score=None, n_jobs=1, *, max_evaluations=None)
```

| Argument | Default | Description |
|---|---|---|
| `objective` | required | Function that receives `{param name: value}` and returns a number, or a tuple with one number per objective for several objectives. `NaN` is treated as the worst possible score. |
| `direction` | required | `'minimize'` or `'maximize'`. For several objectives, a list with one direction per objective. |
| `weights` | `None` | Several objectives only: positive weights that sum up to 1, used to choose the [best compromise](../guides/multi-objective.md#the-best-compromise). Equal weights by default. |
| `score_names` | `None` | Name of the score column (a string), or one name per objective (a list). |
| `num_generations` | `None` | Stop after this number of generations, generation 0 included. |
| `timeout` | `None` | Stop after this number of seconds. Checked at the end of every generation. |
| `stop_score` | `None` | Stop when the best score reaches this value (one value per objective for several objectives). |
| `n_jobs` | `1` | Parallel processes to evaluate the objective: a positive integer, or `-1` for every CPU core. On macOS and Windows the objective must be picklable (a module-level function, no lambdas); on Linux processes are forked and any callable works. |
| `max_evaluations` | `None` | Keyword only. Stop after the first generation in which the objective has been called this many times; the run may exceed it by at most one generation. A generation with no new genome to evaluate stops the run (`NO NEW SOLUTIONS TO EVALUATE`); this is a heuristic that can end a run early in small discrete spaces without random immigrants. |

At least one of `num_generations`, `timeout`, `stop_score` or `max_evaluations` is required. Returns a `Results`.

## `Results`

| Attribute | Description |
|---|---|
| `best_score` | Best score found (a tuple for several objectives). |
| `best_individual` | Params of the best solution. |
| `execution_time` | Duration of the optimization, e.g. `'0 hours 01 minutes 12.304512 seconds'`. |
| `num_evaluations` | Number of calls made to the objective (each distinct genome is evaluated once while it is cached). |
| `best_per_generation_dataframe` | Best solution of every generation, from best to worst. The index is the generation. |
| `last_generation_individuals_dataframe` | Every individual of the last generation, from best to worst. |
| `pareto_front_dataframe` | Several objectives only: the Pareto front found, from the best to the worst compromise. |
| `history_dataframe` | One row per recorded generation: `generation`, `num_evaluations`, the best score of each objective and the population statistics of each objective (`<score>_min`, `<score>_q25`, `<score>_median`, `<score>_q75`, `<score>_max`). |
| `top_solutions_dataframe` | Single objective only: the (up to 100) best distinct solutions ever evaluated, from the best to the worst. Empty for several objectives (use `pareto_front_dataframe`). |
| `direction` | What was optimized: `'minimize'`, `'maximize'` or one direction per objective. |
| `score_names` | Names of the score columns (always a list, `['best_score']` when no names were given). |
| `genealogy` | The family tree of the solutions (`None` for an empty `Results`). `genealogy.ancestors(best_id)` returns a list of `Node` tuples (`id`, `parents`, `generation`, `origin`, `fitness` and `genes`, a dict by param name), oldest first, ending with the solution itself. `origin` is `'random'`, `'crossover'` or `'mutation'`; `parents` are the ids of the two parents (empty for random individuals) and `generation` is the birth generation. |
| `log_params` | Names of the params searched in log scale (empty list when there are none). |
| `best_id` | Id of the best solution in the `genealogy` (`None` for an empty `Results`). |

The solution tables have a `generation` column, one column per score and one column per param. They are bounded for
long runs: with more than 10 000 generations (fewer with many params, see [How it works](../guides/how-it-works.md#long-runs-and-memory))
`history_dataframe` and `best_per_generation_dataframe` keep an evenly spread subset of the generations, always
including the first and the last one.

## `Visualizer`

```python
from genopt.visualization import Visualizer   # pip install genopt[plot]
```

`Visualizer(results)` draws a `Results`. It raises `ValueError` for an empty `Results` and
`ImportError` (`pip install genopt[plot]`) when plotly is missing. Every method returns a `plotly.graph_objects.Figure`
and accepts `title: str | None = None`. See [Visualization](../guides/visualization.md).

| Method | Description |
|---|---|
| `convergence(x='generation')` | Best score so far, population median and middle half. `x` is `'generation'` or `'evaluations'`. One panel per objective. |
| `pareto_front()` | Non dominated solutions: scatter for 2 objectives, 3D scatter for 3, parallel coordinates for more. `ValueError` for single objective runs. |
| `parameter_evolution()` | Params of the best solution per generation (up to 12 params). |
| `evolution_tree(animate=True)` | Ancestry of the chosen solution (at most 1 500 solutions); with `animate`, play button and slider. |
| `report(path, plotlyjs='inline', title=None)` | Writes one self-contained HTML page with every figure and returns `path`. `plotlyjs='cdn'` loads plotly.js from the CDN instead; `title` replaces the header (default "genopt optimization report"). |

## `Parameters`

```python
from genopt.parameters import Parameters
```

| Method | Returns | Description |
|---|---|---|
| `Parameters.suggest_int(low, high, log=False)` | `{'type': 'int', 'low': low, 'high': high, 'log': log}` | Any integer between `low` and `high`, both included. `low` and `high` must be integers (Python or NumPy). With `log=True` it is drawn uniformly in log scale (`low` must be greater than 0, else `ValueError`). |
| `Parameters.suggest_float(low, high, log=False)` | `{'type': 'float', 'low': low, 'high': high, 'log': log}` | Any float between `low` and `high`. With `log=True` it is drawn uniformly in log scale (`low` must be greater than 0, else `ValueError`). |
| `Parameters.suggest_categorical(choices)` | `{'type': 'categorical', 'choices': choices}` | One of the choices (non empty list of strings). |
