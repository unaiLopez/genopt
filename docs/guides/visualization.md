# Visualization

`Visualizer` turns `Results` into interactive [plotly](https://plotly.com/python/) figures with one colorblind-safe
theme: indigo for the data, amber for the chosen solution.

```bash
pip install "genopt[plot]"
```

```python
from genopt.visualization import Visualizer

viz = Visualizer(results)
viz.convergence().show()
viz.report('report.html')
```

Every method returns a `plotly.graph_objects.Figure` (`.show()`, `.write_html(...)`, restyle it) and accepts
`title=`. `import genopt` never imports plotly.

## `convergence(x='generation')`

The best score so far, the population median and its middle half. `x='evaluations'` compares runs by cost. The axis
turns logarithmic for positive scores spanning more than three orders of magnitude. One panel per objective.

![Convergence](../images/convergence.png)

## `pareto_front()`

The non-dominated solutions coloured by generation, the best compromise in amber: a scatter for 2 objectives, a 3D
scatter for 3, parallel coordinates for 4 or more. Hover for scores and genes.

![Pareto front with 2 objectives](../images/pareto_front_2d.png)
![Pareto front with 3 objectives](../images/pareto_front_3d.png)

## `parameter_evolution()`

One small chart per parameter (up to 12): its value in the best solution so far, per generation. Shows which
parameters settle early.

![Parameter evolution](../images/parameter_evolution.png)

## `evolution_tree()`

The ancestry of the chosen solution: x is the generation, darker markers are fitter, the marker shape is the
origin (random, crossover, mutation, local search), lines join parents and children, and the amber path is the main
lineage. **Play** animates its growth (at most 20 frames; `animate=False` for a static tree). At most 1 500 solutions are drawn, and
very old ancestors of long runs may be missing (see [memory](how-it-works.md#memory)).

![Evolution tree](../images/evolution_tree.png)

## `report(path)`

One self-contained HTML page with a summary and every figure. It embeds plotly.js (about 4 MB) to work offline;
`plotlyjs='cdn'` makes it much smaller.

The figures on this page come from `python scripts/make_figures.py`.
