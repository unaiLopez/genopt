# Multi-objective optimization

With competing goals (accuracy and model size, speed and cost) genopt returns **every best trade-off**, the Pareto
front, and you choose among them.

```python
results = optimizer.optimize(
    objective,                                # returns (accuracy, number_of_features)
    direction=['maximize', 'minimize'],       # one per objective
    weights=[0.8, 0.2],                       # optional: picks the best compromise
    score_names=['accuracy', 'number_of_features'],
    num_generations=30,
)
results.pareto_front_dataframe
```

## Pareto dominance

Minimizing objectives $f_1, \dots, f_m$, solution $A$ **dominates** $B$ when it is no worse in any objective and
better in at least one:

$$
A \prec B \iff f_i(A) \le f_i(B)\ \text{for all } i \quad \text{and} \quad f_j(A) < f_j(B)\ \text{for some } j.
$$

The non-dominated solutions form the **Pareto front**: improving one objective there means worsening another.

| Solution | Accuracy (max) | Features (min) | |
|---|---|---|---|
| A | 0.95 | 30 | on the front |
| B | 0.90 | 10 | on the front |
| C | 0.88 | 25 | dominated by B |

Dominance compares objective by objective, so the scale of each objective does not matter.

## The search

Genopt follows [NSGA-II](https://doi.org/10.1109/4235.996017):

1. **Sort by fronts**: first the non-dominated, then those dominated only by the first front, and so on. Within a
   front, the most isolated solutions come first, which spreads the population along the front. The isolation is the
   crowding distance $d_i = \sum_{k=1}^{m} \frac{f_k(i + 1) - f_k(i - 1)}{f_k^{\max} - f_k^{\min}}$, where
   $i \pm 1$ are the neighbours of $i$ along objective $k$ (the ends get $d_i = \infty$).
2. **Survival**: the old and new populations are merged and the best `num_population` survive.
3. **Archive**: every non-dominated solution found is kept, up to `num_population`; the most crowded go first.

Selection, crossover and mutation are the same as with one objective, and genopt
[learns which methods to use](how-it-works.md#choosing-the-methods) from the children that dominate both parents.
[Exploration](how-it-works.md#exploration) uses random individuals or more children, not local searches. Unlike a weighted
sum of the objectives, this also covers concave fronts, such as the one of DTLZ2 (second figure):

![Pareto front found for ZDT1](../images/pareto_front_2d.png)
![Pareto front found for DTLZ2 with 3 objectives](../images/pareto_front_3d.png)

*6 variables, 40 individuals, 80 generations ([`scripts/make_figures.py`](https://github.com/unaiLopez/genopt/blob/master/scripts/make_figures.py)).*

## The best compromise

`best_individual` and `best_score` are the front solution with the highest weighted sum
$S = \sum_{k=1}^{m} w_k\  \hat{f}_k$, where $\hat{f}_k \in [0, 1]$ is objective $k$ normalized from its worst (0) to
its best (1) value on the front. The weights are non-negative and sum to 1; by default they are equal. They do not
change the search, only which solution is reported first in every table. A reported best is never dropped from the
archive unless a solution that dominates it replaces it.

`stop_score` takes one value per objective and stops when the best compromise reaches all of them:

```python
optimizer.optimize(objective, direction=['maximize', 'minimize'], stop_score=[0.95, 20], timeout=600)
```

## Results

| Attribute | Content |
|---|---|
| `best_score`, `best_individual` | The best compromise: one score per objective, and its parameters. |
| `pareto_front_dataframe` | The front, best compromise first. |
| `best_per_generation_dataframe` | The best compromise of each generation. |
| `last_generation_individuals_dataframe` | The last population, by front and crowding distance. |

Score columns are named after `score_names` (default `best_score_0`, `best_score_1`...).
