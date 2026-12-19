# Visualization

`genopt.visualization.Visualizer` turns the `Results` of an optimization into interactive, publication-quality
[plotly](https://plotly.com/python/) figures that share one calm, colorblind-safe theme: indigo for the data, amber for
the chosen solution, thin grid lines and direct labels.

```bash
pip install "genopt[plot]"
```

```python
from genopt import GeneticOptimizer
from genopt.visualization import Visualizer

results = GeneticOptimizer(params, num_population=100).optimize(objective, 'minimize', num_generations=100)
viz = Visualizer(results)
viz.convergence().show()
viz.report('report.html')
```

`import genopt` never imports plotly; `genopt.visualization` raises an `ImportError` that tells you to install the extra.
Every method returns a `plotly.graph_objects.Figure`, so you can restyle it, `.show()` it, or save it with
`fig.write_html('figure.html')`. All of them accept `title=` to replace the default title.

## Convergence

`viz.convergence(x='generation')` draws the best score so far (step line), the median of each population (dotted) and the
middle half of the population (band), with the final value labelled. Use `x='evaluations'` to compare runs by cost.
The score axis turns logarithmic when the scores are positive and span more than three orders of magnitude. With several
objectives there is one panel per objective and the line is the best compromise so far.

![Convergence](../images/convergence.png)

## Pareto front

`viz.pareto_front()` (multiple objective runs) shows the non dominated solutions, coloured by the generation where each
was found, with the best compromise in amber:

- 2 objectives: scatter plot with the front connected by a thin line.
- 3 objectives: rotatable 3D scatter.
- 4 or more: parallel coordinates, darker lines are better compromises and every axis has its better direction up.

Hover a solution to read its scores, its generation and its genes.

![Pareto fronts](../images/pareto_fronts.png)

## Parameter evolution

`viz.parameter_evolution()` has one small chart per param (up to 12) with the value in the best solution found so far,
generation by generation. It shows which params settle early and which keep moving. Categorical params get a categorical
axis, log-scale params (`Results.log_params`) a log axis.

![Parameter evolution](../images/parameter_evolution.png)

## Evolution tree

`viz.evolution_tree()` shows the ancestry of the chosen solution: x is the generation, every marker is a solution
(darker is fitter; circle, diamond and square are random, crossover and mutation) and lines join each solution to its
parents. The amber path is the main lineage, following the fitter parent from the chosen solution back to its oldest
known ancestor. Press **Play** (or drag the slider) to watch the tree grow generation by generation; hover a node for its
origin, scores and genes (at most 8 genes are listed). The animation has at most 20 frames (generations are bucketed
evenly; the slider shows the generation reached) and no tweening, which keeps the report small (a 1 500 generation,
3 objective run is about 7 MB, 5 MB of it plotly.js). `animate=False` returns the static tree.

The tree shows at most 1 500 solutions: the main lineage and then the solutions closest to it. The genealogy that feeds
it is itself bounded (see [How it works](how-it-works.md#long-runs-and-memory)), so very old ancestors of a long run may
be missing.

![Evolution tree](../images/evolution_tree.png)

## HTML report

`viz.report('report.html')` writes one self-contained page, with a summary (best score, evaluations, generations,
execution time and number of params) and every figure in a card. It works offline because plotly.js is embedded once
(about 4 MB); pass `plotlyjs='cdn'` for a much smaller file that needs internet access. `title='My run'` replaces the header and
page title (default "genopt optimization report").

## Regenerating the figures of this page

```bash
python scripts/make_figures.py             # needs plotly and Node.js with Playwright + Chromium
python scripts/make_figures.py --review    # also screenshots variants (4 objectives, one generation...)
```
