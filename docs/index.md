# genopt

Optimization with genetic algorithms: describe what can change and what to optimize, and genopt evolves the
solutions.

- Any objective (a Python function) and any search space (floats, integers, categories, log scales, lists).
- One or [several objectives](guides/multi-objective.md), with Pareto fronts.
- Nothing to tune: it [learns](guides/learning.md#priors-learning-which-method-works) which methods work best during each run.
- Precise: [local searches](guides/learning.md#local-search-fine-tuning-the-numbers) fine-tune the numbers of the best solutions.
- Reproducible, parallel, with an evaluation budget and bounded memory.
- Interactive [figures](guides/visualization.md) and a [benchmark](benchmark/index.md) that scores every change.

```bash
pip install genopt
pip install "genopt[plot]"   # optional: interactive figures
```

```python
from genopt import GeneticOptimizer, Parameters

params = {'x': Parameters.suggest_float(-10, 10), 'y': Parameters.suggest_int(-10, 10)}

def objective(solution):
    return (solution['x'] - 3) ** 2 + (solution['y'] + 2) ** 2

results = GeneticOptimizer(params, random_state=42).optimize(objective, 'minimize', num_generations=30)
print(results.best_individual)   # {'x': 3.0, 'y': -2}
```

Next:

- [Getting started](getting-started.md) and [practical tips](guides/tips.md).
- [Priors and local search, explained](guides/learning.md), and all the details of [how it works](guides/how-it-works.md).
- [API reference](reference/api.md) and [example notebooks](https://github.com/unaiLopez/genopt/tree/master/examples).
- [What's new](versions.md) in each version.
