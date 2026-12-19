# Changelog

All notable changes to genopt are documented here. The format follows [Keep a Changelog](https://keepachangelog.com).

## [0.11.0] - Unreleased

### Added
- Documentation site (mkdocs-material, strict build in CI, published to GitHub Pages from `master`) and `docs/index.md`.
  Install its dependencies with `pip install -e ".[docs]"`.
- `genopt.visualization.Visualizer` (`pip install genopt[plot]`): interactive plotly figures with one consistent theme.
  `convergence()` (best so far and the population band, by generation or evaluation), `pareto_front()` (2D, 3D or
  parallel coordinates), `parameter_evolution()` (small multiples), `evolution_tree()` (ancestry of the chosen solution,
  with a play button and a generation slider) and `report(path)` (one self-contained HTML page).
  `import genopt` never imports plotly. `Results.log_params` lists the log-scale params.
  `report(path, title=...)` sets the header of the page. The evolution tree animation has at most 20 frames and
  no tweening (no stray point in the corner), so a long run's report is about 7 MB instead of 20 MB.

- Redesigned benchmark chart (`genopt.benchmark.figure.figure`): problem and seed counts in every row label, one dot per
  problem, a top axis that explains the scale (remaining error compared with a random point), a legend and footnotes
  (dagger for categories with fewer than 5 seeds). New speed chart `speed_figure` (`--speed-figure PATH.html`, with the
  baseline change when `--compare` is used) and a plain-language `description` on every speed case.
  `python docs/scripts/make_figures.py --benchmark` regenerates `docs/images/benchmark.png` and `benchmark_speed.png`.

### Changed
- Documentation: every formula is written in LaTeX (`$...$`, `$$...$$`) and the site renders it with MathJax
  (`pymdownx.arithmatex`); the benchmark report prints its formulas in LaTeX too.
- The benchmark reports a **score from 0 to 100** ($100 \cdot \min(\text{digits}, 8) / 8$: $0$ = a random point, every $+12.5$ points
  is an error $10\times$ smaller, $100$ = solved) with 95 % bootstrap confidence intervals over the seeds (2 000 replicates,
  deterministic) for every problem, category and the suite, a text barplot in the markdown report and a figure
  (`--figure PATH.html`, `docs/images/benchmark.png`). The optimizer and the accuracy are unchanged: the baseline is
  now 45.1 / 100 (first baseline: 36.5 on 82 problems).
  The `high-dimensional` problems use 5 seeds instead of 3 and the other categories 10, chosen with a 40-seed study
  (3 760 runs): with 10 seeds the suite interval has the nominal 95 % coverage and a width of about $\pm 1$ point, with 3
  it covered only 81 % in the high-dimensional category (`docs/benchmark.md`, "How many seeds are enough"). `--tolerance` is now in points (default 0.25,
  the former 0.02 digits). `baseline.json` and `results.json` store the per-seed digits (`seeds`); old baselines
  can still be compared by their means. See `docs/benchmark.md`.
- The new default `crossover_type='sbx'` and the per-run random generator change the results for the same seed
  compared with 0.10.
- Parallel evaluation (`n_jobs`) forks the worker processes on Linux (Python 3.14 would otherwise pickle the objective);
  on macOS and Windows the objective must be picklable.
- The final benchmark baseline (`docs/benchmark/baseline.json`) was regenerated deliberately: 3.614 on the full
  suite of 103 problems (the previous commit said 3.612; the code of the last commits moved it by +0.002).
- Numeric genes (`int`, `float`, also with `log=True`) mutate with a bounded polynomial mutation (small steps most of
  the time) instead of a uniform re-draw, and the new default `crossover_type='sbx'` (simulated binary crossover)
  recombines them in a normalized `[0, 1]` space. Benchmark score 2.779 -> 3.614. The previous crossovers are still
  available. Results for a given seed differ from previous versions.
- `Environment` is renamed to `GeneticOptimizer` (`genopt/optimizer.py`). `Environment` keeps working with a
  `DeprecationWarning` and will be removed in 1.0.0; importing `genopt` alone never warns.
- Packaging moved from `setup.py`, `setup.cfg` and `requirements.txt` to `pyproject.toml`. The version lives in
  `genopt.__version__`. Install for development with `pip install -e ".[dev]"`.
- The package ships a `py.typed` marker.
- `random_state` no longer seeds (or changes) Python's `random` and NumPy's global random state. Each `optimize()`
  call draws from its own `numpy.random.Generator`, so optimizations are reproducible and independent of each other.
  Results for a given seed differ from previous versions.

### Fixed
- `best_per_generation_dataframe` is thinned (evenly spread over the run) past `memory.HISTORY_SIZE` generations (fewer in
  high dimensions), so very long runs keep a bounded number of rows.
- SBX copies a numeric gene unchanged when both parents have it (no encode/decode drift that caused cache misses).
- The objective is no longer called again for elite individuals, survivors or genomes that were already evaluated:
  a bounded cache (`cache_size`, default 100 000 genomes; `0` disables it, e.g. for noisy objectives) remembers the
  scores, duplicates inside a generation are evaluated once and `n_jobs > 1` creates one process pool per
  `optimize()` call instead of one per generation. With `max_evaluations`, the run stops when a generation has no new genome
  to evaluate (`NO NEW SOLUTIONS TO EVALUATE`, a heuristic stop). The cache keys genes by type, so `0`, `False` and
  `0.0` in a fixed list keep their own scores, and `num_evaluations` is right even when the objective raises.
- The evaluation cache is also bounded by the total number of cached genes (2 000 000), so it stays small in high dimensions.
- `Individual` no longer stores the objective (`Individual(params, genome)`, `Individual.random(params, rng)`).

### Added
- Genealogy of the solutions (`genopt/genealogy.py`): `Individual` has `id`, `parents`, `origin`
  (`'random'`, `'crossover'` or `'mutation'`) and `generation`; `Results.genealogy.ancestors(Results.best_id)` returns the
  lineage of the best solution. It only keeps the ancestors of living individuals and reported solutions
  (at most 100 000 individuals), so it stays bounded in long runs.
- Bounded memory for long runs (`genopt/memory.py`): the history keeps at most 10 000 generations evenly spread over
  the run (always the first and the last), the 100 best distinct solutions are kept in a heap, and the Pareto archive
  never exceeds twice its size. New `Results` fields: `history_dataframe` (best score and population
  min/q25/median/q75/max per generation and objective, with `num_evaluations`), `top_solutions_dataframe`
  (single objective), `direction` and `score_names`. `best_per_generation_dataframe` is built from the history.
- `Parameters.suggest_float(low, high, log=False)` and `Parameters.suggest_int(low, high, log=False)`: log-scale params
  (`low` must be greater than 0), sampled and mutated uniformly in log space. The param dictionaries now have a `log` key.
  Integer params are drawn with a different formula, so seeded runs with `suggest_int` differ from previous versions.
- Benchmark category `log-scale` (3 problems).
- Benchmark category `high-dimensional`: sphere, ellipsoid, rosenbrock, rastrigin, ackley and onemax with 100, 300 and
  1 000 dimensions (5 seeds, full suite only; `Problem.seeds`), and the speed case `float-1000d`.
- `genopt.benchmark`: a reproducible benchmark with 82 problems (unimodal, multimodal, classic, integer, mixed,
  combinatorial and multi-objective) run with `python -m genopt.benchmark`. CI fails when the score drops below
  `docs/benchmark/baseline.json`. See `docs/benchmark.md`.
- Benchmark speed metric: optimizer overhead per evaluation (excluding the objective) for seven cases, also relative
  to a calibration workload so machines are comparable. `--compare` fails when it is more than `--speed-tolerance`
  (50 %) slower than the baseline; `--no-speed` skips it. See `docs/benchmark.md`.
- `optimize(..., max_evaluations=N)` (keyword only) stops after the first generation that reaches `N` objective calls,
  and `Results.num_evaluations` reports the calls made.
- `random_state` also accepts a `numpy.random.Generator` (used as is, so successive calls differ). Invalid values raise `ValueError`.
- `from genopt import GeneticOptimizer`.
- `from genopt import GeneticOptimizer, Parameters, Results` and `genopt.__version__`.
- Optional extras: `genopt[plot]`, `genopt[dev]` and `genopt[docs]`.

### Removed
- The root `benchmark/` folder (Optuna notebooks). A reproducible benchmark will live inside the package.
