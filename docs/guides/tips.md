# Practical tips

## How many evaluations and individuals

Give genopt as many evaluations as you can afford with `max_evaluations`. If they are few, use a small population: the
default of 100 spends the first 100 evaluations on random solutions. Mean score of the 52
[benchmark](../benchmark/index.md) problems with one objective and up to 10 parameters (5 seeds, higher is better):

| Evaluations | `num_population=10` | `20` | `50` | `100` |
|---:|---:|---:|---:|---:|
| 100 | **41.3** | 35.3 | 29.3 | 19.9 |
| 300 | 60.2 | **61.9** | 55.1 | 45.8 |
| 1000 | 75.0 | 76.2 | **76.8** | 76.0 |
| 3000 | 85.0 | 85.6 | 85.4 | **88.6** |

With up to 300 evaluations, use 10 or 20 individuals. From 1000 on, the default is fine. The other arguments rarely need
changes.

## Constraints

Subtract a penalty that grows with the violation (add it when minimizing). It must be large enough that no invalid solution
beats a valid one:

```python
def area(solution):   # the largest rectangle with a perimeter of at most 20
    width, height = solution['width'], solution['height']
    excess = max(0, 2 * (width + height) - 20)
    return width * height - 100 * excess
```

If a solution can't be evaluated at all, return `float('nan')`: it counts as the worst score. An exception stops the run.

## Noisy objectives

If the same solution can give different scores:

- Use `GeneticOptimizer(..., cache_size=0)`, so a repeated solution is evaluated again.
- Average several evaluations inside the objective: with $k$ of them the noise is $\sqrt{k}$ times smaller.
- `best_score` is optimistic, because the luckiest evaluation wins and the best solutions keep their score. Evaluate the
  final solution again.

## Slow objectives

- `n_jobs=-1` uses every core. It pays off when the objective takes much longer than sending a solution to another
  process.
- `timeout` and `stop_score` stop the run early; they are checked after each generation.

## When to use something else

- **Few evaluations and a very expensive objective** (tens of evaluations): Bayesian optimization is designed for that.
- **Exact gradients available**, such as training a neural network: use them.
- **Linear or convex problems**: a specific solver gives the exact optimum.
