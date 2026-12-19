# genopt

Optimization with genetic algorithms. Describe what can change and what to optimize, and genopt evolves the solutions:
model hyperparameters, feature subsets, equation variables, designs...

- Any objective (a plain Python function), any search space (floats, integers, categories, log scales).
- Single and [multi-objective](guides/multi-objective.md) optimization with Pareto fronts.
- Reproducible runs, parallel evaluation, an evaluation budget and bounded memory for very long runs.
- Interactive [visualization](guides/visualization.md) and a [benchmark](benchmark/index.md) that scores every change from 0 to 100.

## Install

```bash
pip install genopt
pip install "genopt[plot]"   # optional: interactive figures (plotly)
```

## Quickstart

```python
from genopt import GeneticOptimizer
from genopt.parameters import Parameters

params = {
    'x': Parameters.suggest_float(-10, 10),
    'y': Parameters.suggest_int(-10, 10),
    'kernel': Parameters.suggest_categorical(['linear', 'poly', 'rbf']),
}

def objective(individual):
    penalty = 0 if individual['kernel'] == 'rbf' else 5
    return (individual['x'] - 3) ** 2 + (individual['y'] + 2) ** 2 + penalty

if __name__ == '__main__':
    optimizer = GeneticOptimizer(params=params, num_population=50, random_state=42)
    results = optimizer.optimize(objective=objective, direction='minimize', num_generations=30)
    print(results.best_score, results.best_individual)
```

## Next steps

- [Getting started](getting-started.md): search spaces, objectives, stop criteria and results.
- [How it works](guides/how-it-works.md): selection, crossover, mutation, the evaluation cache and memory bounds.
- [API reference](reference/api.md): every argument and result.
