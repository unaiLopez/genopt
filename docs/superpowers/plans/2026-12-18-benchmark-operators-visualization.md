# GeneticOptimizer rename, explicit RNG, benchmark, efficient evaluations, float operators, visualization and bounded memory — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the optimizer a clear name and an explicit random generator, make every future change of genopt measurable with a broad, reproducible benchmark that runs in CI, and use
it to ship: no wasted evaluations, strong operators for numeric params, a professional interactive `Visualizer`
(convergence, Pareto front, parameter evolution and an animated evolution tree) and bounded memory for long runs.

**Architecture:** The benchmark is a subpackage (`genopt.benchmark`, run with `python -m genopt.benchmark`) that
runs the library's *default* configuration on ~80 problems, scores each run with one scale-free metric and compares
the suite score against a committed baseline, so CI fails when a change makes genopt worse. The optimizer gets a
small evaluation layer (bounded cache + one process pool) and numeric genes are handled in a normalized `[0, 1]`
space, which makes log-scale params, polynomial mutation and SBX crossover one formula each. Everything that grows
with the run (cache, history, genealogy, archive) has a fixed upper bound.

**Tech Stack:** Python ≥ 3.10, numpy, pandas; plotly (optional extra `genopt[plot]`); pytest; mkdocs-material for the
documentation site; GitHub Actions.

**Spec:** the user's request in this session (items 1, 2, 3, 6, 10 and 11 of the improvement list, plus the rename of `Environment` and the explicit random generator), summarized in
*Global Constraints*.

## Global Constraints

- Work on branch `feature/benchmark-visualization-memory`.
- All code, comments and docs in English. Clean code, simplest design that works, small focused files.
- Runtime dependencies stay `numpy>=1.21.3` and `pandas>=1.3.4`; plotly is only required by `genopt.visualization`
  (`pip install genopt[plot]`) and fails with a clear message when missing.
- Python 3.10 to 3.14, tested in CI with the oldest dependencies on 3.10 (as today).
- The public API stays backwards compatible: `from genopt.environment import Environment` keeps working with a
  `DeprecationWarning` until 1.0.0, `from genopt.parameters import Parameters` keeps working; new arguments are
  optional and keyword-only where they are new.
- No code in `genopt` uses the global random state (`random`, `np.random.*` functions); randomness comes from one
  `np.random.Generator` passed explicitly.
- Every user-visible change gets an entry in `CHANGELOG.md`; type hints on every public signature (`py.typed`).
- The root `benchmark/` folder (Optuna notebooks) is removed: the benchmark lives in the package and runs in CI.
- Benchmark results must be bit-for-bit reproducible for a given code version (fixed seeds, no time-based stops).
- The benchmark measures accuracy (deterministic, gated) and speed (optimizer overhead per evaluation, gated
  with a loose tolerance, normalized by a calibration workload).
- No structure may grow without bound with the number of generations or evaluations.
- Everything is documented in `docs/` (served with mkdocs) and the README.

## Review Focus

- Code that still uses `Environment` (imports from `genopt.environment` or `genopt`) must run unchanged and show a
  `DeprecationWarning` that names `GeneticOptimizer`. Test in Task 2.
- A user who seeds `np.random` / `random` in their own program must get the same random numbers after calling
  `optimize()` as before. Test in Task 3.
- Unhashable fixed-list values (e.g. `[[1, 2], {'a': 1}]`) as genes: caching must not crash; genomes fall back to a
  `repr` key. Test in Task 6.
- Noisy objectives: users must be able to turn caching off (`cache_size=0`) and then elite individuals are still not
  re-evaluated (documented). Test in Task 6.
- `log=True` with `low <= 0` must raise a `ValueError`; int log ranges with `low == high` must work. Test in Task 7.
- Parallel evaluation (`n_jobs > 1`) with a lambda objective on Linux (fork) keeps working and creates one pool per
  run. Test in Task 6.
- `Visualizer` on single-objective, 2/3/4+-objective results and on results without genealogy (e.g. one
  generation) must render without errors. Test in Task 11.

---

### Task 1: Packaging with pyproject.toml

**Files:**
- Create: `pyproject.toml`, `genopt/py.typed`
- Modify: `genopt/__init__.py`, `.github/workflows/ci-cd.yml`, `docs/releasing.md`, `README.md`, `.gitignore`
- Delete: `setup.py`, `setup.cfg`, `requirements.txt`, `benchmark/`
- Test: `tests/test_package.py`

**Interfaces:**
- Produces: `genopt.__version__ == '0.11.0'`; `from genopt import Environment, Parameters, Results` (renamed in Task 2);
  extras `plot = ['plotly>=5.0']`, `dev = ['pytest>=7.1.2', 'pyflakes', 'plotly>=5.0']`,
  `docs = ['mkdocs-material>=9']`.

- [ ] **Step 1:** Write `test_public_api_is_exported` (imports above, `__version__` is a `str`) and
  `test_version_matches_pyproject` (reads `pyproject.toml` with `tomllib` on 3.11+, skipped on 3.10).
- [ ] **Step 2:** Run `python -m pytest tests/test_package.py -v` → FAIL (ImportError).
- [ ] **Step 3:** `pyproject.toml` with setuptools backend, `version` dynamic from `genopt.__version__`,
  `packages.find include = ['genopt*']`, `package-data = {'genopt' = ['py.typed']}`, same metadata/classifiers as
  `setup.py`. `genopt/__init__.py` exports the classes and `__version__`.
- [ ] **Step 4:** CI installs with `pip install -e .[dev]` (plus oldest deps on 3.10), smoke test uses
  `from genopt import ...`, the "already on PyPI" warning says "bump `__version__` in genopt/__init__.py". Update
  `docs/releasing.md` and README "Development". Delete the old files and `benchmark/`.
- [ ] **Step 5:** `python -m pytest tests -q` → all pass; `python -m build && twine check --strict dist/*` → PASSED.
- [ ] **Step 6:** Commit `Package with pyproject.toml and export the public API`.

### Task 2: Rename `Environment` to `GeneticOptimizer` with a deprecation period

`Environment` says nothing about what the class does; `GeneticOptimizer` does. Users' code must keep working and be
told how to migrate, following the usual deprecation practice: warn first, remove in the next major version.

**Files:**
- Create: `genopt/optimizer.py` (the class, moved from `genopt/environment.py`), `CHANGELOG.md`
  (Keep a Changelog format; every later task adds its entry under `## [0.11.0] - Unreleased`)
- Modify: `genopt/environment.py` (only the deprecated alias), `genopt/__init__.py`, `tests/*.py`, `examples/**`,
  `README.md`, `docs/*.md`, `.github/workflows/ci-cd.yml` (smoke test)
- Test: `tests/test_deprecations.py`

**Interfaces:**
- Produces: `genopt.optimizer.GeneticOptimizer` (same arguments and behavior as `Environment`), exported as
  `from genopt import GeneticOptimizer`. `genopt.environment.Environment` is a subclass of `GeneticOptimizer` whose
  `__init__` emits `DeprecationWarning('Environment is deprecated and will be removed in genopt 1.0.0. Use
  GeneticOptimizer instead.', stacklevel=2)`; `genopt.Environment` is served by a module-level `__getattr__`
  (PEP 562) that returns that alias, so importing `genopt` alone never warns.
  Every later task in this plan uses `GeneticOptimizer` and `genopt/optimizer.py`.

- [ ] **Step 1:** Tests: `test_genetic_optimizer_is_exported`; `test_environment_still_works_and_warns` (both import
  paths, `pytest.warns(DeprecationWarning, match='GeneticOptimizer')`, same results as `GeneticOptimizer` with the
  same seed); `test_importing_genopt_does_not_warn` (`warnings.simplefilter('error')` + fresh import in a
  subprocess); `isinstance(Environment(...), GeneticOptimizer)`.
- [ ] **Step 2:** Run `python -m pytest tests/test_deprecations.py -v` → FAIL (ImportError).
- [ ] **Step 3:** Move the class with `git mv genopt/environment.py genopt/optimizer.py` (keeps history), rename it,
  recreate `genopt/environment.py` with the alias; rename `tests/test_environment.py` to `tests/test_optimizer.py`
  and use the new name everywhere (tests, examples, docs, README, CI smoke test). Configure pytest
  (`[tool.pytest.ini_options] filterwarnings = ['error::DeprecationWarning:genopt.*']`) so the library itself never
  uses a deprecated name.
- [ ] **Step 4:** `python -m pytest tests -q` → PASS; `grep -rn "Environment" genopt examples docs README.md` only
  shows the alias, the changelog and the migration note in `docs/api-reference.md`.
- [ ] **Step 5:** Commit `Rename Environment to GeneticOptimizer and deprecate the old name`.

### Task 3: Explicit random generator: never touch the global random state

Today `random_state` calls `random.seed` and `np.random.seed`, which silently changes the random state of the
user's program (and of any other library). Follow NumPy's recommendation (SPEC 7): one `np.random.Generator`
created from the seed and passed explicitly to every random operation.

**Files:**
- Modify: `genopt/optimizer.py`, `genopt/selection.py`, `genopt/crossover.py`, `genopt/mutation.py`,
  `genopt/search_space.py`, `genopt/individual.py`, `genopt/utils.py`, their tests
- Test: `tests/test_random_state.py`

**Interfaces:**
- Produces: `GeneticOptimizer(..., random_state: int | np.random.Generator | None = None)`. Each `optimize()` call
  creates `rng = np.random.default_rng(self.random_state)`: an int seed makes every call reproducible on its own,
  a `Generator` is used as is (and advances), `None` gives fresh entropy. The `rng` is a parameter of every random
  function, never stored in a module and never global:
  `Selection.select(individuals, number_of_pairs, rng)`, `Crossover.crossover(parent_1, parent_2, rng)`,
  `Mutation.mutate(child, rng)`, `Individual.random(params, rng)`, `search_space.random_gene(space, rng)`,
  `search_space.mutate_gene(gene, space, rng)`, `utils.random_choice(values, rng)` (keeps mixed types).
  The roulette uses `rng.choice(len(individuals), size=2, p=weights)` instead of `random.choices`; the `random`
  module is no longer imported anywhere in `genopt`. Every later task takes `rng` the same way.

- [ ] **Step 1:** Tests: `test_optimize_does_not_change_the_global_random_state` (save `random.getstate()` and
  `np.random.get_state()`, run with `random_state=0`, assert both unchanged); `test_same_seed_same_results` and
  `test_optimize_twice_with_a_seed_gives_the_same_results`; `test_different_seeds_give_different_results`;
  `test_generator_is_accepted_and_advances` (two calls with one `Generator` differ, two fresh `default_rng(0)`
  agree); `test_interleaved_optimizers_are_independent` (running B between two runs of A does not change A's
  results); invalid `random_state` (e.g. `'a'`) raises `ValueError`.
- [ ] **Step 2:** Run `python -m pytest tests/test_random_state.py -v` → FAIL.
- [ ] **Step 3:** Thread `rng` through the operators; update their unit tests to pass `np.random.default_rng(0)`.
  `grep -rn "np.random\.\(rand\|randint\|choice\|uniform\|seed\)\|import random" genopt` → no matches.
- [ ] **Step 4:** `python -m pytest tests -q` → PASS. Commit `Use an explicit random generator instead of the global
  random state`.

### Task 4: `max_evaluations` stop criterion and evaluation count

**Files:**
- Modify: `genopt/optimizer.py`, `genopt/results.py`
- Test: `tests/test_optimizer.py`

**Interfaces:**
- Produces: `GeneticOptimizer.optimize(..., *, max_evaluations: int | None = None)`; `Results.num_evaluations: int` (calls made
  to the objective). Stops after the first generation where `num_evaluations >= max_evaluations` (it may overshoot
  by at most one generation; documented).

- [ ] **Step 1:** Tests `test_max_evaluations_stops_the_run` (pop 10, `max_evaluations=55` → stops with
  `55 <= num_evaluations < 65`), `test_num_evaluations_counts_objective_calls` (counter in the objective equals
  `results.num_evaluations`), `test_max_evaluations_alone_is_a_valid_stop_criterion`, invalid values raise.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Count in `_evaluate`; add the criterion to `stop_reasons` and `_validate_optimize_arguments`.
- [ ] **Step 4:** Run `python -m pytest tests -q` → PASS. Commit `Add max_evaluations stop criterion`.

### Task 5: Benchmark subpackage, CI gate and baseline of the current algorithm

**Files:**
- Create: `genopt/benchmark/__init__.py`, `__main__.py` (CLI), `problem.py` (Problem dataclass + scoring),
  `functions_continuous.py`, `functions_discrete.py`, `functions_multi_objective.py`, `metrics.py`, `runner.py`,
  `report.py`, `docs/benchmark/baseline.json`, `docs/benchmark.md` (how it works), `docs/benchmark-results.md` (generated)
- Modify: `.github/workflows/ci-cd.yml`
- Test: `tests/test_benchmark.py`

**Interfaces:**
- Produces:
  - `Problem(name, category, params, objective, direction, budget, optimum=None, true_front=None)`; objectives are
    picklable callable instances.
  - `metrics.quality(regret: float) -> float = clip(-log10(max(regret, 1e-8)), 0, 8)` ("digits of precision").
  - Single objective regret `(best - optimum) / (reference - optimum)` in minimization space, `reference` = median
    of 1 000 random points (seed 0). Multi objective regret `1 - HV(found) / HV(true_front)`, objectives normalized
    with the true front's ideal/nadir, reference point `1.1` in every objective.
  - `metrics.hypervolume(points: np.ndarray, reference: np.ndarray) -> float`, exact for 2 and 3 objectives.
  - `runner.run(suite: str, jobs: int) -> dict` → `{'version', 'suite', 'problems': {name: {'category', 'final',
    'anytime', 'random_search'}}, 'categories': {...}, 'score': float}`; `final` = mean quality over seeds of the
    returned result, `anytime` = mean quality at 10/25/50/100 % of the budget (tracked by an objective wrapper).
    Suite score = mean of category means.
  - CLI: `python -m genopt.benchmark [--suite quick|full] [--jobs N] [--output PATH] [--compare BASELINE]
    [--markdown PATH] [--tolerance 0.02]`; exit code 1 when `score < baseline_score - tolerance`.
- Problems (budget = `clip(1000 * dims, 2000, 20000)` evaluations, `GeneticOptimizer` defaults, seeds 0–9 full / 0–2 quick):
  - unimodal (d = 2, 10, 30): sphere, ellipsoid, rosenbrock, zakharov, bent cigar, discus, dixon-price,
    sum of different powers; plateau: step.
  - multimodal (d = 2, 10, 30): rastrigin, ackley, griewank, schwefel, levy, styblinski-tang.
  - low-dimensional classics with their known optima: branin, six-hump camel, goldstein-price, beale, easom,
    three-hump camel, himmelblau, cross-in-tray, holder table, eggholder, shubert, michalewicz-2, hartmann-3,
    hartmann-6.
  - integer: integer sphere (d = 10, [-100, 100]), integer rastrigin (d = 10), integer rosenbrock (d = 5).
  - mixed: floats + ints + categoricals with shifts per category; a hyperparameter-like surrogate.
  - combinatorial (fixed lists): onemax 50/100, leading-ones 30, deceptive trap (k = 4, 40 bits), NK landscape
    (N = 20, K = 3, exhaustive optimum), knapsack 30 (dynamic programming optimum), max-cut 20 (exhaustive), string
    matching (20 letters, 26 values each).
  - multi-objective: ZDT1, ZDT2, ZDT3, ZDT4, ZDT6, DTLZ1 (3 obj), DTLZ2 (3 obj), Schaffer, Fonseca-Fleming,
    bi-objective knapsack 15 (exhaustive front).
  - Quick suite: every problem with `dims <= 10`.

- [ ] **Step 1:** Tests: every problem's objective at its known optimum gives `optimum` (or lies on the true front);
  `quality` edge values (`regret 1 → 0`, `0 → 8`); `hypervolume` against hand-computed 2D/3D cases; the runner on a
  2-problem suite is deterministic (two runs equal); CLI compare returns exit 1 on a fabricated better baseline.
- [ ] **Step 2:** Run → FAIL. **Step 3:** implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** `python -m genopt.benchmark --suite full --jobs 4 --output docs/benchmark/baseline.json
  --markdown docs/benchmark-results.md` and keep the numbers in the commit message (baseline of the old algorithm).
- [ ] **Step 6:** CI job `benchmark` (needs `test`): runs the full suite, `--compare docs/benchmark/baseline.json`,
  writes the markdown diff to `$GITHUB_STEP_SUMMARY`, uploads `results.json` as artifact. Commit
  `Add reproducible benchmark that gates CI`.

### Task 6: No wasted evaluations (cache, elite, single pool)

**Files:**
- Create: `genopt/evaluation.py`
- Modify: `genopt/optimizer.py`, `genopt/individual.py`, `genopt/crossover.py`
- Test: `tests/test_evaluation.py`, `tests/test_optimizer.py`

**Interfaces:**
- Produces: `EvaluationCache(max_size)` — LRU `genome_key -> fitness` (`OrderedDict`), `__contains__`, `get`, `put`,
  `__len__`; `genome_key(genome) -> Hashable` (tuple, `repr` fallback). `Evaluator(objective, n_jobs, cache)` —
  context manager owning one `multiprocessing.Pool`, `evaluate(individuals)` fills `fitness` only where it is
  `None`, looks up the cache, evaluates each distinct genome once, counts `num_evaluations`.
  `GeneticOptimizer(..., *, cache_size: int = 100_000)`; the cache replaces `history_genomes` (random individuals avoid
  cached genomes). `Individual` no longer stores the objective.

- [ ] **Step 1:** Tests: elite is not re-evaluated (counter == `num_evaluations` and, for a fixed list space with
  64 genomes, `num_evaluations <= 64` after 50 generations); duplicates inside a generation are evaluated once;
  cache is bounded (`max_size=10`); unhashable genes work; `cache_size=0` disables the cache; one pool per run
  (patch `Pool` and count constructions); lambda objective with `n_jobs=2`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** implement. **Step 4:** Run all tests → PASS.
- [ ] **Step 5:** Run the benchmark with `--compare`; expected: same or better score. Commit
  `Never evaluate a genome twice`.

### Task 6b: Speed benchmark (optimizer overhead per evaluation)

Accuracy alone does not show whether a version got slower. The speed metric is the time genopt itself spends per
evaluation, **excluding the objective** (that is the user's cost, not ours): `overhead per evaluation (µs) =
(wall time of optimize − time inside the objective) / num_evaluations`. Timings vary between machines, so the score
is also expressed relative to a fixed calibration workload measured on the same machine at the same time, which
makes runs on a laptop and on a CI runner comparable. Timing follows `timeit` practice: sequential runs, best of
several repeats.

**Files:**
- Create: `genopt/benchmark/speed.py`
- Modify: `genopt/benchmark/__main__.py`, `genopt/benchmark/report.py`, `docs/benchmark.md`, `CHANGELOG.md`,
  `docs/benchmark/baseline.json`, `docs/benchmark-results.md`
- Test: `tests/test_benchmark_speed.py`

**Interfaces:**
- Produces: `speed.SPEED_CASES` — representative cases run with the library defaults, `max_evaluations=10_000`,
  `random_state=0`, `verbose=0` and a cheap objective: `float-10d`, `float-30d`, `fixed-lists-50` (binary lists),
  `mixed` (floats + ints + categoricals), `multi-objective-2`, `multi-objective-3`.
  `speed.calibration_seconds() -> float` — best of 5 runs of a fixed pure Python + numpy workload (~50 ms).
  `speed.measure(repeats: int = 3) -> dict` → `{'cases': {name: {'overhead_us': float, 'relative': float}},
  'overhead_us': geometric mean, 'relative': geometric mean}` where `relative = overhead per evaluation /
  calibration time` (dimensionless, stored ×10⁶ for readability). Per case: best (minimum) of `repeats`.
  The objective time is accumulated by a timing wrapper with `time.perf_counter`.
  Results JSON gets a top-level `'speed'` key; it is excluded from the bit-for-bit determinism check.
  CLI: speed runs by default after the accuracy suite (sequentially, never in the process pool); `--no-speed`
  skips it; `--speed-tolerance 0.5`: compare mode fails when `relative` is more than 50 % slower than the
  baseline's (large enough for runner noise, small enough to catch an accidental O(n²)). The markdown report gets a
  speed table: case, overhead µs/evaluation, relative, change vs baseline.

- [ ] **Step 1:** Tests: `measure(repeats=1)` on a reduced case list (allow `measure(cases=..., max_evaluations=...)`)
  returns positive finite numbers for every case; the overhead excludes objective time (an objective that sleeps
  1 ms gives an overhead far below 1 000 µs); compare mode fails on a fabricated baseline 2× faster and passes on
  one 1.2× faster; the accuracy part of two runs stays identical while `speed` differs.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Regenerate `docs/benchmark/baseline.json` and `docs/benchmark-results.md` (accuracy unchanged,
  speed added), document the metric in `docs/benchmark.md`. Commit `Measure the optimizer speed in the benchmark`.

### Task 6c: High-dimensional problems (100, 300 and 1 000 dimensions) and a memory-aware cache

How genopt scales to very high dimensions is a property worth tracking. Measured cost today: 20 000 evaluations of
a sphere take ~1.9 s at d = 100, ~5 s at d = 300 and ~16.5 s at d = 1 000 (≈ 0.8 ms of optimizer overhead per
evaluation, linear in d). With 3 seeds this adds ≈ 2 minutes of wall time on a 4-core CI runner (full suite
≈ 4–5 min in total), which is acceptable; 10 seeds would not be. It also shows that a cache bounded only by the
*number* of genomes is not memory-safe: 20 000 cached genomes of 1 000 genes are hundreds of MB per process.

**Files:**
- Modify: `genopt/evaluation.py`, `genopt/optimizer.py`, the benchmark catalog, `genopt/benchmark/speed.py`,
  `docs/benchmark.md`, `docs/how-it-works.md`, `CHANGELOG.md`, `docs/benchmark/baseline.json`,
  `docs/benchmark-results.md`
- Test: `tests/test_evaluation.py`, `tests/test_benchmark.py`

**Interfaces:**
- Produces: `EvaluationCache(max_size, max_genes=MAX_CACHED_GENES)` with `MAX_CACHED_GENES = 2_000_000` in
  `genopt/evaluation.py`: it evicts least recently used genomes while either the number of genomes exceeds
  `max_size` or the total number of cached genes exceeds `max_genes` (≈ 80 MB worst case whatever the dimension).
  `cache_size` keeps its meaning (maximum genomes); the gene cap is internal and documented.
- Benchmark category `high-dimensional`: sphere, ellipsoid, rosenbrock, rastrigin, ackley at d = 100, 300 and
  1 000 (same bounds as the low-dimensional versions) and onemax with 100, 300 and 1 000 bits; budget 20 000
  evaluations; **3 seeds** (0–2) in the full suite (a per-problem `seeds` field, default 10); not in the quick suite.
  The 10/30-dimensional problems stay in their categories.
- Speed benchmark: add the case `float-1000d` with `max_evaluations=2_000` (per-case evaluation count).

- [ ] **Step 1:** Tests: the cache never holds more than `max_genes` genes (1 000-gene genomes, `max_genes=10_000`
  → ≤ 10 genomes) and still honours `max_size`; the high-dimensional problems exist with 3 seeds and are excluded
  from the quick suite; their objectives at `optimum_genes` give `optimum`.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Run the full benchmark, report the wall time and the high-dimensional scores, regenerate the
  baseline (scores of the other categories must not change). Commit `Benchmark high-dimensional problems and bound
  the cache by genes`.

### Task 7: Normalized numeric genes and log-scale params

**Files:**
- Modify: `genopt/parameters.py`, `genopt/search_space.py`
- Test: `tests/test_parameters.py`, `tests/test_search_space.py`

**Interfaces:**
- Produces: `Parameters.suggest_float(low, high, log=False)`, `Parameters.suggest_int(low, high, log=False)`
  (`{'type', 'low', 'high', 'log'}`); `search_space.encode(gene, space) -> float in [0, 1]` and
  `decode(unit, space) -> gene`. Ints map unit intervals of equal width (linear) or equal log width to each value:
  `decode(u) = low + floor(u * (high - low + 1))` (clipped), `encode(v) = (v - low + 0.5) / (high - low + 1)`;
  log versions use `log(low)` … `log(high + 1)` for ints and `log(low)` … `log(high)` for floats.
  `random_gene` = `decode(uniform(0, 1))`. Benchmark gets a `log-scale` category (hyperparameter surrogate with
  learning rate in `[1e-6, 1]`, regularization in `[1e-8, 0.1]`, trees in `[1, 1000]` int log).

- [ ] **Step 1:** Tests: `decode(encode(v)) == v` for every int in small linear/log ranges and for random floats;
  log floats sampled uniformly in log space (median of 10 000 samples of `[1e-6, 1]` ≈ `1e-3`); `log=True` with
  `low <= 0` raises; `low == high` works.
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5:** benchmark compare, commit `Support log-scale params`.

### Task 8: Polynomial mutation and SBX crossover for numeric genes

**Files:**
- Modify: `genopt/search_space.py` (mutation of one gene), `genopt/crossover.py`
- Test: `tests/test_mutation.py`, `tests/test_crossover.py`

**Interfaces:**
- Produces: numeric `mutate_gene` = bounded polynomial mutation (Deb) in unit space with
  `MUTATION_DISTRIBUTION_INDEX = 20`; an int that decodes to the same value moves to a random neighbour inside its
  bounds. `crossover_type='sbx'`: simulated binary crossover (`SBX_DISTRIBUTION_INDEX = 15`, children clipped to
  `[0, 1]`, swapped with probability 0.5) on numeric genes, uniform swap on categorical and fixed-list genes.

```
polynomial mutation of u in [0, 1] (eta = distribution index, r ~ U(0, 1)):
  if r < 0.5: delta = (2r + (1 - 2r) * (1 - u) ** (eta + 1)) ** (1 / (eta + 1)) - 1
  else:       delta = 1 - (2(1 - r) + 2(r - 0.5) * u ** (eta + 1)) ** (1 / (eta + 1))
  u' = clip(u + delta, 0, 1)
SBX of u1, u2 (r ~ U(0, 1)):
  beta = (2r) ** (1 / (eta + 1)) if r <= 0.5 else (1 / (2(1 - r))) ** (1 / (eta + 1))
  c1, c2 = 0.5 * ((1 + beta) u1 + (1 - beta) u2), 0.5 * ((1 - beta) u1 + (1 + beta) u2)
```

- [ ] **Step 1:** Tests: mutated floats stay in bounds and the median absolute step is < 10 % of the range; mutated
  ints always differ and stay in bounds (including `high - low == 1`); SBX children are in bounds, keep categorical
  genes from a parent and their mean equals the parents' mean in unit space (before clipping).
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Benchmark compare; adopt as default (`crossover_type='sbx'`) only if the suite score improves and no
  category drops by more than the tolerance. Record numbers in `docs/how-it-works.md`. Commit.

### Task 9: Bounded memory for long runs: history, top solutions, archive

**Files:**
- Create: `genopt/memory.py`
- Modify: `genopt/optimizer.py`, `genopt/results.py`, `genopt/pareto.py`
- Test: `tests/test_memory.py`, `tests/test_results.py`, `tests/test_pareto.py`

**Interfaces:**
- Produces: `ThinnedHistory(max_size)` — `append(item)`; when `len > max_size` keeps every other item (always the
  first and the last), so it covers the whole run with at most `max_size` items; `items() -> list`.
  `TopSolutions(max_size)` — the best distinct genomes ever evaluated (single objective), a heap;
  `ParetoArchive` gets a hard cap `2 * max_size` (beyond it protection is dropped except for the current best).
  Constants in `genopt/memory.py`: `HISTORY_SIZE = 10_000`, `TOP_SOLUTIONS_SIZE = 100`.
  Results: `history_dataframe` (per generation: `generation`, `num_evaluations`, best and population
  `min/q25/median/q75/max` per objective), `top_solutions_dataframe` (single objective),
  `best_per_generation_dataframe` built from the thinned history; `direction` and `score_names` stored.

- [ ] **Step 1:** Tests: `ThinnedHistory(8)` after 1 000 appends has ≤ 8 items incl. first and last; a 3 000
  generation run with `HISTORY_SIZE` patched to 50 keeps ≤ 50 rows and the cache ≤ `cache_size`; top solutions are
  distinct and sorted; archive never exceeds `2 * max_size` on a 2 000 generation MO run.
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5:** Commit `Bound every structure that grows with the run`.

### Task 10: Genealogy of the solutions

**Files:**
- Create: `genopt/genealogy.py`
- Modify: `genopt/individual.py`, `genopt/optimizer.py`, `genopt/results.py`
- Test: `tests/test_genealogy.py`

**Interfaces:**
- Produces: `Individual.id: int`, `Individual.parents: tuple[int, ...]`, `Individual.origin: str` in
  `('random', 'crossover', 'mutation')`, `Individual.generation: int` (birth). `Genealogy(max_nodes=100_000)` with
  `add(individual)`, `prune(roots: Iterable[int])` (drops nodes no root descends from; above `max_nodes` drops the
  oldest generations), `ancestors(id) -> list[Node]`, `Node(id, parents, generation, origin, genes, fitness)`.
  Roots each generation: population, archive or top solutions, current best. `Results.genealogy`,
  `Results.best_id`.

- [ ] **Step 1:** Tests: the best individual's ancestry reaches generation 0 and every edge goes to an older
  generation; pruning keeps the size ≤ `max_nodes`; elite survivors keep their id.
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5:** Commit `Track the genealogy of the solutions`.

### Task 11: Visualizer

**Files:**
- Create: `genopt/visualization/__init__.py` (`Visualizer`), `genopt/visualization/theme.py` (template, palette),
  `genopt/visualization/tree.py` (layout of the evolution tree), `docs/visualization.md`,
  `docs/scripts/make_figures.py` (rewritten: HTML figures + PNG screenshots with Playwright)
- Test: `tests/test_visualization.py` (skipped without plotly)

**Interfaces:**
- Consumes: `Results` fields of Tasks 4, 9 and 10.
- Produces: `Visualizer(results)` with methods returning `plotly.graph_objects.Figure`: `convergence()` (best so
  far + population band per generation, x by generation or evaluations), `pareto_front()` (2D/3D scatter coloured
  by generation, best compromise highlighted; parallel coordinates for > 3 objectives), `parameter_evolution()`
  (genes of the best solution per generation, small multiples), `evolution_tree(animate=True)` (ancestry of the
  chosen solution, x = generation, play button and slider revealing it generation by generation, hover shows genes
  and score), `report(path)` (one self-contained HTML with every figure). Styling follows the dataviz skill.

- [ ] **Step 1:** Tests: each method returns a `Figure` with traces for single objective, 2/3/4 objectives, and a
  1-generation run; `report` writes an HTML containing every title; clear `ImportError` without plotly.
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5:** Screenshot every figure, review them visually. Commit.

### Task 12: Documentation site, defaults and final baseline

**Files:**
- Create: `mkdocs.yml`, `docs/index.md`
- Modify: `README.md`, `docs/*.md`, `.github/workflows/ci-cd.yml`, `docs/benchmark/baseline.json`
- Test: `mkdocs build --strict`

- [ ] **Step 1:** mkdocs-material site (nav: Home, Getting started, How it works, Multi-objective, Visualization,
  Benchmark, API reference, Releasing); CI job `docs` builds with `--strict` and deploys to GitHub Pages on master.
- [ ] **Step 2:** Update README (features, log params, `max_evaluations`, `cache_size`, Visualizer, benchmark badge
  and summary), getting-started, how-it-works (operators, cache, memory bounds), api-reference.
- [ ] **Step 3:** Run the full benchmark, write `docs/benchmark/baseline.json` and `docs/benchmark-results.md`,
  report old vs new per category.
- [ ] **Step 4:** `python -m pytest tests -q`, `pyflakes`, `mkdocs build --strict`, `python -m build` → all pass.
  Commit and push.
