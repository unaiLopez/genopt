# Contributing

```bash
git clone https://github.com/unaiLopez/genopt && cd genopt
pip install -e ".[dev,docs]"
```

## Checks

CI runs them on every pull request:

```bash
python -m pytest tests
python -m pyflakes genopt tests scripts
mkdocs build --strict
python scripts/run_notebooks.py --check   # needs nbclient, ipykernel and scikit-learn
python -m genopt.benchmark --suite full --jobs 4 --compare docs/benchmark/baseline.json
```

If the results of the optimizer change on purpose, [regenerate the baseline](../benchmark/index.md#running-it).

## The code

| Module | Contents |
|---|---|
| `optimizer.py` | `GeneticOptimizer` and the loop over the generations. |
| `search_space.py`, `parameters.py` | Genomes as arrays, the unit space and the ranges. |
| `priors.py` | The prior that learns which method to use. |
| `breeding.py`, `selection.py`, `crossover.py`, `mutation.py` | The children. |
| `exploration.py`, `local_search.py` | Random individuals, BFGS and MA-ES. |
| `evaluation.py` | The cache and the parallel evaluation. |
| `pareto.py` | Dominance, NSGA-II and the archive. |
| `genealogy.py`, `history.py`, `memory.py`, `results.py` | What the run remembers and returns. |
| `benchmark/`, `visualization/` | The benchmark and the figures. |

## Scripts

| Command | What it does |
|---|---|
| `python scripts/make_figures.py` | Draws the figures of the documentation. `--benchmark` draws only the two of the benchmark. |
| `python scripts/run_notebooks.py` | Runs the example notebooks and saves their outputs. `--check` saves nothing. |
| `python scripts/profile_speed.py` | Shows where genopt spends its time, by stage. |

The figures need `kaleido` and Chrome or Chromium (`BROWSER_PATH`).
