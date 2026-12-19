# Multi-objective optimization

Real problems often have competing goals: a more accurate model that uses more features, a faster design that costs
more. Genopt optimizes several objectives at once and returns **every best trade-off**, so you choose with the full
picture.

```python
results = optimizer.optimize(
    objective=objective,                      # returns (accuracy, number_of_features)
    direction=['maximize', 'minimize'],       # one direction per objective
    weights=[0.8, 0.2],                       # optional: what the best compromise favors
    score_names=['accuracy', 'number_of_features'],
    num_generations=30,
)
```

## Pareto dominance

Solution $A$ **dominates** solution $B$ ($A \prec B$, minimizing every objective $f_1, \dots, f_m$) when $A$ is at least as good as $B$ in every objective and strictly better in at
least one:

$$
A \prec B \iff f_i(A) \le f_i(B)\ \text{for all } i \quad \text{and} \quad f_j(A) < f_j(B)\ \text{for some } j.
$$

For an objective that is maximized, the inequalities are reversed. A solution that no other solution dominates is **Pareto optimal**: improving one of its objectives
requires worsening another. The set of Pareto optimal solutions is the **Pareto front**.

| Solution | Accuracy (max) | Features (min) | |
|---|---|---|---|
| A | 0.95 | 30 | Pareto optimal |
| B | 0.90 | 10 | Pareto optimal: less accurate than A but much smaller |
| C | 0.88 | 25 | Dominated by B, which is better in both objectives |

Dominance compares solutions objective by objective, so it does not depend on the scale of the objectives
(accuracy in $[0, 1]$, features in the tens) or on outliers.

## How genopt searches

Genopt follows the ideas of [NSGA-II](https://doi.org/10.1109/4235.996017), the reference evolutionary algorithm
for multiple objectives:

1. **Sorting by Pareto front.** The population is split in fronts: the non dominated individuals, then the ones
   dominated only by the first front, and so on. Within a front, the most isolated individuals (largest **crowding
   distance**) come first, which keeps the population spread along the whole front. For a solution $i$ of a front
   with $m$ objectives, the crowding distance adds the normalized gap between its two neighbours in every objective
   (solutions at the ends get an infinite distance):

   $$
   d_i = \sum_{k=1}^{m} \frac{f_k(i + 1) - f_k(i - 1)}{f_k^{\max} - f_k^{\min}}
   $$

   where $i \pm 1$ are the neighbours of $i$ when the front is sorted by objective $k$.
2. **Survival of the best.** The previous and the new population are merged and the best `num_population`
   individuals survive, so good trade-offs are never lost during the search.
3. **Pareto archive.** Every non dominated solution found is stored in an archive of up to `num_population`
   solutions. When it is full, the most crowded solutions are removed first.

Selection, crossover and mutation work exactly as for a single objective: they only need the population ordered
from best to worst.

The figure shows the fronts found for two classic benchmark problems with five variables. ZDT2 has a concave front,
which approaches based on a weighted sum of the objectives cannot cover: they only find its two ends.

![Pareto fronts found for ZDT1 and ZDT2](images/pareto_fronts.png)

*100 individuals, 150 generations. Generated with [`docs/scripts/make_figures.py`](https://github.com/unaiLopez/genopt/blob/master/docs/scripts/make_figures.py).*

## The best compromise

`results.best_individual` and `results.best_score` are a single solution of the Pareto front: the best compromise
according to `weights`.

1. Each objective is normalized between its best ($1$) and worst ($0$) value in the final Pareto front.
2. The weighted sum $S = \sum_{k=1}^{m} w_k\, \hat{f}_k$ of the normalized objectives $\hat{f}_k \in [0, 1]$ is computed for every solution of the front.
3. The solution with the highest weighted sum is the best compromise.

Weights $w_k$ must be positive or zero and sum up to $1$ ($\sum_k w_k = 1$). Without weights, every objective weighs the same. Weights do not
change the search: only which solution of the front is reported as the best.

The same reference is used for every table, so the first row of `best_per_generation_dataframe` and of
`pareto_front_dataframe` is always the best compromise. The solutions reported as best are never removed from the
archive to make room, only replaced by solutions that dominate them, so a better compromise found early is never
lost.

## Stopping on a score

`stop_score` takes one value per objective. The optimization stops when the best compromise reaches every value:

```python
results = optimizer.optimize(objective, direction=['maximize', 'minimize'], stop_score=[0.95, 20], timeout=600)
```

## Results

| Attribute | Content |
|---|---|
| `best_score` | Tuple with one score per objective of the best compromise. |
| `best_individual` | Params of the best compromise. |
| `pareto_front_dataframe` | The Pareto front found, from the best to the worst compromise. |
| `best_per_generation_dataframe` | Best compromise of every generation, from the best to the worst. |
| `last_generation_individuals_dataframe` | Last population, sorted by Pareto front and crowding distance. |

Score columns are named after `score_names`, or `best_score_0`, `best_score_1`, ... by default.
