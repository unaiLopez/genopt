# API reference

```python
from genopt import GeneticOptimizer, Parameters
from genopt.visualization import Visualizer   # pip install "genopt[plot]"
```

## `GeneticOptimizer(params, ...)`

| Argument | Default | Description |
|---|---|---|
| `params` | required | `{name: list of values}` or `{name: Parameters range}`. See [search space](../getting-started.md#search-space). |
| `num_population` | `100` | Individuals per generation. |
| `selection_rate` | `0.5` | Share of the non-elite population replaced by children, in $[0, 1]$. |
| `selection_type` | `'roulette'` | `'roulette'`, `'tournament'` or `'ranking'` ([selection](../guides/how-it-works.md#selection)). |
| `tournament_size` | `5` | Contestants per tournament, at least 2. |
| `crossover_type` | `'sbx'` | `'sbx'`, `'one-point'`, `'two-point'`, `'three-point'` or `'uniform'` ([crossover](../guides/how-it-works.md#crossover)). |
| `mutation_type` | `'single-gene'` | `'single-gene'` or `'multiple-genes'` ([mutation](../guides/how-it-works.md#mutation)). |
| `prob_mutation` | `0.1` | Probability that a child mutates. |
| `elite_rate` | `0.1` | Share of the best that survive unchanged. |
| `verbose` | `1` | `0` silent, `1` best per generation, `2` every step. |
| `random_state` | `None` | An integer (each `optimize()` is reproducible) or a `numpy.random.Generator`. The global random state is never touched. |
| `cache_size` | `100_000` | Keyword only. Genomes remembered to avoid re-evaluation; `0` for noisy objectives. |

Invalid arguments raise `ValueError`. `Environment`, the old name, still works with a `DeprecationWarning` until 1.0.0.

## `optimize(objective, direction, ...)`

| Argument | Default | Description |
|---|---|---|
| `objective` | required | Receives `{name: value}`, returns a number (or one per objective). `NaN` is the worst score. |
| `direction` | required | `'minimize'` or `'maximize'`, or a list with one per objective. |
| `weights` | `None` | Several objectives: non-negative weights summing to 1 that pick the [best compromise](../guides/multi-objective.md#the-best-compromise). |
| `score_names` | `None` | Score column name, or one per objective. |
| `num_generations` | `None` | Generations to run, generation 0 included. |
| `timeout` | `None` | Seconds, checked after each generation. |
| `stop_score` | `None` | Stop when the best score reaches it (one per objective). |
| `n_jobs` | `1` | Processes, or `-1` for all cores. Outside Linux the objective must be picklable (a module-level function). |
| `max_evaluations` | `None` | Keyword only. Stop after the generation that reaches this many objective calls. |

At least one stop criterion is required. Returns `Results`.

## `Results`

| Attribute | Description |
|---|---|
| `best_score`, `best_individual` | The best solution (the best compromise with several objectives). |
| `num_evaluations`, `execution_time` | Objective calls and duration. |
| `best_per_generation_dataframe` | The best of each generation. |
| `last_generation_individuals_dataframe` | The last population, best first. |
| `history_dataframe` | Per generation: `num_evaluations`, best score, and population `_min`, `_q25`, `_median`, `_q75`, `_max` per objective. |
| `top_solutions_dataframe` | One objective: the 100 best distinct solutions. |
| `pareto_front_dataframe` | Several objectives: the front, best compromise first. |
| `genealogy`, `best_id` | Family tree. `genealogy.ancestors(best_id)` lists `Node(id, parents, generation, origin, fitness, genes)`, oldest first; `origin` is `'random'`, `'crossover'` or `'mutation'`. |
| `direction`, `score_names`, `log_params` | What was optimized, the score column names and the log-scale parameters. |

Long runs keep an evenly spread subset of the generations in the history tables ([memory](../guides/how-it-works.md#memory)).

## `Visualizer(results)`

Every method returns a plotly `Figure` and accepts `title=` ([visualization](../guides/visualization.md)).

| Method | Figure |
|---|---|
| `convergence(x='generation')` | Best score and population spread; `x='evaluations'` also works. |
| `pareto_front()` | The front (several objectives only). |
| `parameter_evolution()` | Parameters of the best solution per generation. |
| `evolution_tree(animate=True)` | Ancestry of the best solution. |
| `report(path, plotlyjs='inline', title=None)` | One HTML page with every figure; returns `path`. |

## `Parameters`

| Method | Values |
|---|---|
| `suggest_int(low, high, log=False)` | Integers from `low` to `high`, both included. |
| `suggest_float(low, high, log=False)` | Floats from `low` to `high`. |
| `suggest_categorical(choices)` | One of a non-empty list of strings. |

`log=True` draws uniformly in log scale and needs `low > 0`.
