# Performance and Memory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cut genopt's overhead per evaluation by about 5× at 10 dimensions and 20× at 1 000, cut its memory by 3–5×,
and measure and document both gains with reproducible numbers.

**Architecture:** Genomes become `float64` rows of *codes* (float value, int value, or index of a categorical or
list value), compiled once by a `SearchSpace`. Phase 1 changes only the representation and keeps every result
byte-identical. Phase 2 vectorizes the operators across the population with NumPy, which changes the random stream,
so it is accepted statistically with the benchmark. Measurement comes first (phase 0) and documentation last (phase 4).

**Tech Stack:** Python ≥ 3.10, NumPy (≥ 1.21.3), pandas, `tracemalloc`, `cProfile`, the existing `genopt.benchmark`.

**Spec:** this document. The section *Findings* is the measured evidence every task argues from.

## Findings (measured 2026-12-21, 4 vCPU Linux, Python 3.13.18, NumPy 2.5.3)

The stage table is reproduced by `scripts/profile_speed.py` (Task 4); the others by the commands named in each task.

**Overhead per evaluation** (`genopt.benchmark.speed.measure()`, best of 3; spread of 3 runs in brackets):

| Case | µs / eval | spread |
|---|---:|---:|
| float-10d | 28 | 3 % |
| float-30d | 58 | 7 % |
| float-1000d | 1 520 | 8 % |
| fixed-lists-50 | 67 | 14 % |
| mixed | 35 | 10 % |
| multi-objective-2 / -3 | 48 / 46 | 10 % / 11 % |
| geometric mean | 75 | 9 % |

Scale cases (Task 3; Python 3.12, `docs/benchmark/baseline.json`): `float-10000d` 18 032 µs per evaluation and a peak
of 228 MB; `long-run` (population 10, 200 000 evaluations, 23 595 generations) 38.7 µs and 91 MB. On the same run
`float-10d` takes 27.4 µs and 7.9 MB, `float-1000d` 1 756 µs and 98 MB.

**Where the overhead goes** (cProfile, share of genopt time excluding the objective):

| Stage | float-10d | float-1000d | fixed-lists-50 | multi-objective-2 |
|---|---:|---:|---:|---:|
| random individuals (46 per generation, gene by gene) | 29 % | 36 % | 50 % | 21 % |
| SBX crossover (gene by gene) | 35 % | 46 % | 10 % | 25 % |
| evaluate: `genome_key` + cache | 15 % | 13 % | 24 % | 10 % |
| NSGA-II deduplication with `genome_key` | – | – | – | 18 % |
| selection, sort, genealogy, top solutions, history, mutation | 20 % | 5 % | 15 % | 26 % |

**Per-generation micro-benchmarks** (population 100: 22 SBX pairs, 46 random individuals, 100 keys), µs:

| d | stage | current | NumPy | Numba |
|---:|---|---:|---:|---:|
| 10 | SBX | 621 | 33 (19×) | 10 (64×) |
| 10 | random individuals | 337 | 4 (77×) | – |
| 10 | genome keys | 135 | 10 (14×) | – |
| 1000 | SBX | 57 398 | 725 (79×) | 571 (100×) |
| 1000 | random individuals | 30 965 | 168 (184×) | – |
| 1000 | genome keys | 9 520 | 32 (297×) | – |
| 1000 | `as_dict` for the objective (100) | 3 400 | 4 624 from an array (0.7×) | – |

Once vectorized, building the dict the objective receives is the largest remaining cost at high dimension.

**Benchmark suite** (one seed of each of the 103 problems × its seeds, 1 process): 56 CPU-minutes, of which genopt
overhead 33 min (58 %), the random-search reference 20 min (36 %), objectives 3 min (5 %). `high-dimensional` is 73 %.

**Memory** (`tracemalloc` peak of one run; bytes per stored gene):

| Run | peak MB | evaluation cache MB | genealogy MB |
|---|---:|---:|---:|
| float-10d, 200 000 evals | 92 | 79 (100 000 genomes, 79 B/gene) | 8 |
| float-1000d, 20 000 evals | 125 | 81 (2 000 genomes, 40 B/gene) | 28 |
| fixed-lists-50, 100 000 evals | – | 46 (40 000 genomes, 23 B/gene) | 10 |

A float gene costs 33 B in a list, 40 B in a `genome_key`, 42 B in the objective dict, and 8 B in a `float64` row or in
`row.tobytes()`. The history stays below 2 MB.

**Bit-identity facts:** `rng.random(n)` and `rng.integers(0, highs)` give the same numbers as `n` scalar calls.
Linear decode (`start + u * (end - start)`, clip, floor) is identical in NumPy. NumPy's `**`, `log` and `exp`
differ from Python's in the last bits (about 1e-14). Numba matches Python exactly.

**Numba:** 1.3–3× faster than NumPy on SBX. It needs `numpy>=1.22,<2.6` and llvmlite (172 MB), adds 0.2 s to the
import and about 0.3 s of JIT per kernel on the first call.

## Decision for the maintainer (before Task 9)

- **A. NumPy only (recommended).** No new dependency, the `numpy>=1.21.3` floor and the oldest-dependencies CI job
  stay. Phase 2 changes results, which the benchmark accepts statistically.
- **B. Numba as a dependency.** Phase 2 could stay byte-identical. The cost: a NumPy upper cap, a 196 MB install,
  JIT time on the first `optimize`, and dropping NumPy 1.21. The gain over A is below 2 µs per evaluation, because
  vectorized SBX is already under 2 µs per evaluation.

This plan implements A. Re-profile after Task 11: Numba is only worth it for a remaining loop NumPy cannot vectorize.

## Global Constraints

- English in code, docs and commits. No compatibility shims, deprecated aliases, test-only methods, dead code or
  machine-specific paths (CLAUDE.md).
- No global random state: every random draw comes from the `np.random.Generator` passed in.
- Public API unchanged: `GeneticOptimizer`, `optimize`, `Results`, `Node(id, parents, generation, origin, fitness, genes)`.
  The objective still receives `dict` genes with Python `float`, `int` and the original list or categorical objects.
- No new runtime dependency (option A).
- `tests/test_scale.py` (Task 3) passes in every later task; the `float-10000d` and `long-run` speed cases improve or stay level.
- Phase 1 tasks (5–8): every golden fingerprint of Task 2 unchanged, benchmark `+0.00` on every problem, notebooks unchanged.
- Phase 2 tasks (9–12): suite score not below baseline − 0.25 points (the CI tolerance), and no category whose new
  mean lies outside the baseline's 95 % interval.
- Every number written in docs, README or notebooks comes from a command run on the same machine for before and after.
- Each task: `python -m pytest tests -q`, `python -m pyflakes genopt tests scripts`, `mkdocs build --strict && rm -rf site`.
  Tasks touching `genopt/` also run the full benchmark with `--compare docs/benchmark/baseline.json`.
- Commits authored by the maintainer's git identity, with no Claude trailers (maintainer's request).

## Review Focus

1. Float genes `-0.0` and `0.0` must share one cache key, as `genome_key` did (equal values): test in Task 5.
2. Fixed lists with equal values of different types, or with duplicates (`[0, False, 0.0]`, `[1, 1, 2]`) must keep their
   keys, random draws and mutation choices exactly as today: test in Tasks 5 and 7.
3. Fixed lists of non-scalar objects (`[[1, 2], {'a': 1}, None]`) must reach the objective as the same objects: test in Task 5.
4. Int params beyond the exact `float64` range (`|bound| > 2**53`) must raise `ValueError`, not round silently: test in Task 5.
5. `Results` must still pickle, now that genealogy nodes hold a `SearchSpace`, and `n_jobs=2` must still work: test in Task 8.

---

## Phase 0: Measure first (no behaviour change)

### Task 1: Memory in the speed benchmark

**Files:**
- Modify: `genopt/benchmark/speed.py`, `genopt/benchmark/report.py`, `genopt/benchmark/__main__.py`
- Modify: `docs/benchmark/index.md` (new subsection *Memory* after *Speed*), `docs/benchmark/baseline.json` (regenerated)
- Test: `tests/test_benchmark_speed.py`

**Interfaces:**
- Produces: `measure()` result gains `cases[name]['peak_mb']: float` and top-level `peak_mb: float` (geometric mean).
  `report.memory_passes(results, baseline, tolerance: float) -> bool`, `report.DEFAULT_MEMORY_TOLERANCE = 0.10`,
  CLI flag `--memory-tolerance`.

- [ ] **Step 1: Write failing tests** `test_measure_reports_peak_memory` (every case has `peak_mb > 0`, and the
  geometric mean is between the min and max case) and `test_memory_gate` (`memory_passes` is True at +9 % and False at +11 %
  with tolerance 0.10; True when the baseline has no `peak_mb`, so the first run after this task passes).
- [ ] **Step 2: Run** `python -m pytest tests/test_benchmark_speed.py -q`. Expected: the two new tests FAIL.
- [ ] **Step 3: Implement `_peak_mb(case: SpeedCase, default_evaluations: int) -> float`** with one extra run per case
  under `tracemalloc` (separate from the timed runs, because tracing slows them), then add it to `measure()`, render a
  *Memory* table in `render_markdown` next to the speed table, and gate it in `__main__.main` like `speed_passes`.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Regenerate the baseline** on Python 3.12, the CI version, because peaks depend on the Python version:
  push, then take `results.json` from the `benchmark-results` artifact of the pull request's CI run as
  `docs/benchmark/baseline.json`. Expected: scores `+0.00` on every problem, new `peak_mb` fields only.
- [ ] **Step 6: Document** in `docs/benchmark/index.md`: what `peak_mb` is (`tracemalloc` peak of one run of each case,
  deterministic for a given Python and NumPy) and its gate (`--memory-tolerance`, default 0.10).
- [ ] **Step 7: Commit** `Measure the peak memory of the speed cases`.

### Task 2: Golden-run fingerprints

**Files:**
- Create: `tests/test_reproducibility.py`, `tests/data/golden_runs.json`

**Interfaces:**
- Produces: `fingerprint(results: Results) -> str`, the SHA-256 of `best_score`, `num_evaluations` and the CSV
  (`float_format=repr`) of `history_dataframe`, `top_solutions_dataframe`, `last_generation_individuals_dataframe`,
  `pareto_front_dataframe` and the lineage `results.genealogy.ancestors(results.best_id)`.
  `python -m tests.test_reproducibility --update` rewrites the JSON.

- [ ] **Step 1: Write `test_runs_match_golden_fingerprints`**, parametrized over these configurations (seed 0,
  `max_evaluations=2000`, `verbose=0`): float 10 d with each crossover type; int 5 d with `log=True`; float 3 d with `log=True`;
  categorical 6 d; fixed lists `[0, False, 0.0]` × 3 and `[1, 1, 2]` × 3; mixed (float + int + categorical); each selection
  type; `multiple-genes` mutation; 2 and 3 objectives; `cache_size=0`. Assert `fingerprint(results) == golden[name]`.
- [ ] **Step 2: Generate** the JSON on the current master: `python -m tests.test_reproducibility --update`.
- [ ] **Step 3: Run** `python -m pytest tests/test_reproducibility.py -q` locally, then push: the CI matrix runs it on
  Python 3.10–3.14, including NumPy 1.21.3 and pandas 1.3.4. Expected: PASS everywhere. If the fingerprints differ between
  versions, fingerprint rounded values (`round(x, 12)`) and say why in the docstring.
- [ ] **Step 4: Commit** `Fingerprint reference runs to prove refactors change no result`.

### Task 3: Scale checks: very high dimension and very long runs

**Files:**
- Modify: `genopt/benchmark/speed.py`, `docs/benchmark/index.md` (*Speed* lists the cases), `docs/benchmark/baseline.json`
- Create: `tests/test_scale.py`

**Interfaces:**
- Consumes: `_peak_mb` and `peak_mb` (Task 1).
- Produces: `SpeedCase.num_population: int = 100`, and two new `SPEED_CASES`: `float-10000d` (10 000 float params,
  `max_evaluations=1_000`, description `'10 000 float params'`) and `long-run` (10 float params, `num_population=10`,
  `max_evaluations=200_000`, tens of thousands of generations, past `HISTORY_SIZE`; description from the measured count,
  e.g. `'37 000 generations'`).

- [ ] **Step 1: Write the tests in `tests/test_scale.py`** (each under 10 s on the machine of *Findings*):
  `test_high_dimensional_run_stays_within_gene_bounds`: 20 000 float params, `num_population=20`, `max_evaluations=200`,
  then the evaluation cache holds at most `MAX_CACHED_GENES` genes, the genealogy at most
  `memory.genealogy_size(d) + num_population + memory.TOP_SOLUTIONS_SIZE + 1` nodes, and the history at most
  `memory.history_size(d) + 1` rows;
  `test_peak_memory_is_linear_in_dimension`: the `tracemalloc` peak of that run at 20 000 params is at most 2.2× the peak at
  10 000 params;
  `test_long_run_memory_does_not_grow`: 2 float params, `num_population=10`, `cache_size=1_000`, `memory.HISTORY_SIZE` and
  `memory.GENEALOGY_SIZE` monkeypatched to 1 000. Once every structure is full, the peak at 6 000 generations is at
  most 1.05× the peak at 3 000 generations, the history has at most 1 001 rows, the genealogy at most 1 000 + 10 + 101 nodes,
  and every `Results` dataframe has a bounded number of rows.
- [ ] **Step 2: Run** `python -m pytest tests/test_scale.py -q`. Expected: PASS on the current code, since the bounds
  already exist. A failure is a bug: fix it with a regression test first (CLAUDE.md). The tests then guard every later task.
- [ ] **Step 3: Add the two speed cases** and pass `num_population` to `GeneticOptimizer` in `_overhead_us` and `_peak_mb`.
- [ ] **Step 4: Measure them:** `python -c "from genopt.benchmark.speed import SPEED_CASES, measure; import json;
  print(json.dumps(measure(cases=SPEED_CASES[-2:])))"`. Add their µs per evaluation and `peak_mb` to *Findings* in
  this plan: they are part of the before state.
- [ ] **Step 5: Regenerate the baseline** the way Task 1 Step 5 does (the geometric means change with the new cases),
  and list the nine cases in `docs/benchmark/index.md`.
- [ ] **Step 6: Commit** `Check very high dimensions and very long runs`.

### Task 4: Profiling script and the "before" numbers

**Files:**
- Create: `scripts/profile_speed.py`

**Interfaces:**
- Produces: `python scripts/profile_speed.py [case ...]` prints the stage table of *Findings* (rows: stages, columns: cases,
  share of genopt time excluding the objective) for the cases of `genopt.benchmark.speed.SPEED_CASES`.

- [ ] **Step 1: Implement** with `cProfile` and the stage map of *Findings* (cumulative time of `Crossover.crossover`,
  `Mutation.mutate`, `_random_individuals`, `Selection.select`, `Evaluator.evaluate` minus the objective, `_sort`,
  `ParetoArchive.update`/`best`, `record_generation`, `TopSolutions.update`, `Genealogy.prune` + `_register`, `build_results`).
  Function names that later tasks rename are updated in those tasks.
- [ ] **Step 2: Run it and check** that it reproduces the *Findings* shares within a few points.
- [ ] **Step 3: Record the before state** outside the repository. These files are compared with the after state in Task 14:
  `python -m genopt.benchmark --suite full --jobs 4 --output ../before.json` (writes speed and memory too),
  `python scripts/profile_speed.py > ../before-stages.txt`, and the duration of the last `benchmark` CI job on master
  (`gh api repos/unailopez/genopt/actions/runs?branch=master` → jobs → `benchmark` started/completed).
- [ ] **Step 4: Commit** `Add a profiling script for the optimizer stages`.

## Phase 1: Array genomes, byte-identical results

### Task 5: `SearchSpace`

**Files:**
- Modify: `genopt/search_space.py`, `genopt/parameters.py`
- Test: `tests/test_search_space.py`, `tests/test_parameters.py`

**Interfaces:**
- Produces, in `genopt/search_space.py`:
  - `class SearchSpace` built once from validated `params`, with `names: tuple`, `kinds: np.ndarray` (`FLOAT, INT, CHOICE = 0, 1, 2`),
    `low`, `high`, `unit_start`, `unit_end: np.ndarray`, `log: np.ndarray[bool]`, `choices: tuple` (the list of values, `None` for numeric),
    `canonical: tuple` (per choice column, index → first index with the same `genome_key([value])`),
    `others: tuple` (per choice column, index → list of canonical indexes `j` with `values[j] != values[index]`, in list order).
  - `__len__() -> int`; `to_dict(codes: np.ndarray) -> dict` (Python `float`, `int`, or the original choice object);
    `key(codes: np.ndarray) -> bytes` (`(codes + 0.0).tobytes()`, which maps `-0.0` to `0.0`);
    `random_row(rng) -> np.ndarray` (same draws, in the same order, as today's `Individual.random`).
- `Parameters.suggest_int` raises `ValueError('Int bounds must be within ±2**53.')` beyond that range.

- [ ] **Step 1: Write failing tests:**
  `test_to_dict_restores_python_types` (`{'x': float, 'n': int, 'c': categorical}` → `type(value)` is `float`, `int`, `str`);
  `test_key_merges_negative_zero` (`key([-0.0]) == key([0.0])`);
  `test_fixed_lists_keep_types_and_duplicates` (`[0, False, 0.0]`: three distinct keys; `[1, 1, 2]`: indexes 0 and 1 share a key);
  `test_to_dict_returns_original_objects` (`[[1, 2], {'a': 1}, None]`: `to_dict` returns the same objects, `is`);
  `test_random_row_matches_individual_random` (for float, int log, float log, categorical and mixed spaces: with the same
  seed, 200 rows decoded by `to_dict` equal 200 `Individual.random(params, rng).as_dict()` and the generators end in the
  same state, `rng.random()` equal);
  `test_suggest_int_rejects_bounds_beyond_float64` (`suggest_int(0, 2**53 + 1)` raises).
- [ ] **Step 2: Run** `python -m pytest tests/test_search_space.py tests/test_parameters.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** `random_row` draws `rng.random(d)` at once when every column is numeric and
  `rng.integers(0, lengths)` when every column is a choice (both are bit-identical, see *Findings*), and loops gene by gene
  for mixed spaces. Decode linear columns with NumPy and log columns with `math.exp` gene by gene (NumPy `exp` is not
  bit-identical).
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** `Compile the params into a SearchSpace of float64 codes`.

### Task 6: Individuals, cache and evaluator on codes

**Files:**
- Modify: `genopt/individual.py`, `genopt/evaluation.py`, `genopt/optimizer.py`
- Test: `tests/test_evaluation.py`, `tests/test_optimizer.py`, and the other tests that build an `Individual`

**Interfaces:**
- Consumes: `SearchSpace` (Task 5).
- Produces: `Individual(space: SearchSpace, codes: np.ndarray, *, parents=(), origin='random', generation=0)`, with
  `codes`, `key` (cached `space.key(codes)`), `as_dict()` and `Individual.random(space, rng)`. `genome_key` is deleted.
  `EvaluationCache(max_size: int)` maps `bytes -> fitness`. `Evaluator` sizes it as
  `min(cache_size, max(1, MAX_CACHED_GENES // len(space)))` when `cache_size > 0`, which evicts exactly like the
  current gene count, because every genome of a run has `len(space)` genes. `GeneticOptimizer.space` is built in `__init__`.

- [ ] **Step 1: Port the `genome_key` tests to `SearchSpace.key`**: 0, `False` and 0.0 in one fixed list stay distinct, a
  NumPy scalar and a Python scalar give the same key. Add `test_cache_bound_matches_gene_bound`: with `d = 1000` the cache holds
  `MAX_CACHED_GENES // 1000` genomes. Build test individuals from code arrays: for numeric spaces the codes are the values.
- [ ] **Step 2: Run** `python -m pytest tests -q`. Expected: the ported tests FAIL.
- [ ] **Step 3: Implement.** Operators keep their gene-by-gene math for now, on `codes.tolist()`.
- [ ] **Step 4: Run** `python -m pytest tests -q`. Expected: PASS, including every golden fingerprint.
- [ ] **Step 5: Commit** `Key the evaluation cache by the bytes of the codes`.

### Task 7: Operators on codes

**Files:**
- Modify: `genopt/crossover.py`, `genopt/mutation.py`, `genopt/optimizer.py` (`_random_individuals`)
- Test: `tests/test_crossover.py`, `tests/test_mutation.py`

**Interfaces:**
- Consumes: `SearchSpace.others`, `SearchSpace.canonical`, `Individual.key` (Tasks 5, 6).
- Produces: `Crossover.crossover(parent_1, parent_2, rng)` and `Mutation(mutation_type, prob_mutation, space)` on codes.
  A choice gene mutates to `others[column][index][rng.integers(len(...))]`. The origin becomes `'mutation'` when a code changes.

- [ ] **Step 1: Add** `test_mutation_of_duplicate_list_values` (`[1, 1, 2]`: a gene with value 1 always mutates to 2)
  and `test_mutation_keeps_type_distinct_values` (`[0, False, 0.0]`: from 0 the result is never `False` or 0.0, because
  `0 == False == 0.0`, which is today's behaviour).
- [ ] **Step 2: Run** them. Expected: FAIL (the old signature takes `params`).
- [ ] **Step 3: Implement**, with the random calls in exactly today's order.
- [ ] **Step 4: Run** `python -m pytest tests -q`. Expected: PASS, golden fingerprints unchanged.
- [ ] **Step 5: Commit** `Run crossover and mutation on codes`.

### Task 8: Stored solutions on codes, then verify phase 1

**Files:**
- Modify: `genopt/genealogy.py`, `genopt/history.py`, `genopt/memory.py` (`TopSolutions`), `genopt/optimizer.py`,
  `genopt/visualization/evolution_tree.py` (if it reads `Node.values`)
- Test: `tests/test_genealogy.py`, `tests/test_memory.py`, `tests/test_optimizer.py`

**Interfaces:**
- Produces: `Node(id, parents, generation, origin, fitness, values: np.ndarray, space: SearchSpace)`, with `genes` decoded by
  `space.to_dict(values)`. `GenerationRecord.codes: np.ndarray` replaces `genes`, decoded once in `optimize`. `TopSolutions` keys by `Individual.key`.

- [ ] **Step 1: Write** `test_results_pickle_round_trip` (`pickle.loads(pickle.dumps(results))` keeps `best_individual`
  and `genealogy.ancestors(best_id)[-1].genes`) and `test_parallel_run_matches_sequential` (`n_jobs=2` gives the same
  fingerprint as `n_jobs=1`).
- [ ] **Step 2: Implement.** Nodes store `individual.codes.copy()`.
- [ ] **Step 3: Verify phase 1:** `python -m pytest tests -q` (golden fingerprints unchanged);
  `python -m genopt.benchmark --suite full --jobs 4 --compare docs/benchmark/baseline.json` (`+0.00` on every problem;
  speed and memory lower or equal); `python scripts/run_notebooks.py --check` (unchanged).
- [ ] **Step 4: Record** `python scripts/profile_speed.py` and the speed and memory of the benchmark output in the
  description of the pull request (the gain of phase 1 alone).
- [ ] **Step 5: Commit** `Store genealogy and history as codes`. Open the phase 1 pull request.

## Phase 2: Vectorized generation (results change)

### Task 9: Vectorized kernels

**Files:**
- Modify: `genopt/search_space.py`
- Test: `tests/test_search_space.py`

**Interfaces:**
- Produces, methods of `SearchSpace` on 2-D code arrays (rows = individuals):
  `encode(codes) -> units`, `decode(units) -> codes` (numeric columns; choice columns pass through);
  `random(count: int, rng) -> np.ndarray` (`rng.random((count, d))` for numeric columns, `rng.integers(0, lengths, (count, k))` for choice columns);
  and module functions `sbx(units_1, units_2, rng, eta=15) -> (units, units)`,
  `polynomial_mutation(units, rng, eta=20) -> units`, each drawing its random numbers as whole arrays.

- [ ] **Step 1: Write property tests** (seed 0, 100 000 samples): `decode(encode(x)) == x` for ints and for floats
  within `1e-12`; `random` covers every int and every choice with frequencies within 1 % of uniform; `sbx` keeps equal
  genes, stays in [0, 1] and preserves the mean `(u1 + u2) / 2` within `1e-12` before swapping and clipping;
  `polynomial_mutation` stays in [0, 1] and its median absolute step is within 10 % of the scalar version's (same eta, 100 000 draws each).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** with NumPy only (`np.where`, `np.clip`, `np.floor`, `np.exp`, `np.log`).
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit** `Vectorized encode, decode, SBX and polynomial mutation`.

### Task 10: Batch operators in the generation loop

**Files:**
- Modify: `genopt/selection.py`, `genopt/crossover.py`, `genopt/mutation.py`, `genopt/optimizer.py`
- Test: `tests/test_selection.py`, `tests/test_crossover.py`, `tests/test_mutation.py`, `tests/test_optimizer.py`

**Interfaces:**
- Consumes: Task 9 kernels.
- Produces: `Selection.select(population_size: int, pairs: int, rng) -> np.ndarray[int]` of shape `(pairs, 2)`
  (roulette: one `rng.choice(n, (pairs, 2), p=...)`; tournament: the two lowest of `size` distinct indexes per row, via
  `np.argpartition(rng.random((pairs, n)), size - 1)`; ranking: unchanged pairing);
  `Crossover.crossover(codes_1, codes_2, space, rng) -> np.ndarray` of shape `(2 * pairs, d)` (n-point: sorted cut
  points per row; uniform: a random mask; SBX: Task 9 on numeric columns, a uniform swap elsewhere);
  `Mutation.mutate(codes, space, rng) -> (codes, changed: np.ndarray[bool])`, where choice genes loop only over the genes that mutate;
  `GeneticOptimizer._random_individuals(count, rng, cache)`, which redraws only the duplicated rows, at most `MAX_ATTEMPTS_PER_INDIVIDUAL` times.
  Parents, origins and the genealogy are filled from these arrays.

- [ ] **Step 1: Port** the operator tests to arrays. Keep their assertions (cut points distinct and inside the genome,
  uniform genes come from a parent with their type, tournament winners are the best contestants, mutation changes 1 or
  1..n−1 distinct genes, small spaces still fill the population).
- [ ] **Step 2: Implement.**
- [ ] **Step 3: Run** `python -m pytest tests -q`. Expected: PASS except `tests/test_reproducibility.py` (the stream changed).
- [ ] **Step 4: Commit** `Generate each population with batch operators`.

### Task 11: The remaining per-generation Python

**Files:**
- Modify: `genopt/optimizer.py` (NSGA-II deduplication by `Individual.key`), `genopt/memory.py` (`TopSolutions.update`
  first drops, in NumPy, the fitnesses that cannot enter), `genopt/history.py`
- Test: `tests/test_memory.py`, `tests/test_optimizer.py`

- [ ] **Step 1: Run** `python scripts/profile_speed.py`. Optimize only the stages above 5 % of the time, keeping their
  tests unchanged.
- [ ] **Step 2: Run** `python -m pytest tests -q`. Expected: PASS except the golden fingerprints.
- [ ] **Step 3: Re-check the Numba decision:** if a stage that NumPy cannot vectorize is above 20 %, report its
  share to the maintainer before any other change.
- [ ] **Step 4: Commit** `Vectorize the top solutions and the NSGA-II deduplication`.

### Task 12: Statistical acceptance of phase 2

**Files:**
- Modify: `docs/benchmark/baseline.json`, `docs/benchmark/results.md`, `docs/images/benchmark*.png`, `tests/data/golden_runs.json`,
  `examples/*.ipynb`, `genopt/__init__.py` (minor version: behaviour change)

- [ ] **Step 1: Run** `python -m genopt.benchmark --suite full --jobs 4 --compare docs/benchmark/baseline.json --markdown ../phase2.md`.
  Expected: exit code 0 (suite ≥ baseline − 0.25) and no category marked `*` with a drop. If one drops, find the
  operator responsible: compare each batch operator with its scalar version on the 2 d and 10 d problems of that category.
- [ ] **Step 2: Regenerate** the baseline, the charts (`python scripts/make_figures.py --benchmark`), the golden fingerprints
  (`python -m tests.test_reproducibility --update`) and the notebooks (`python scripts/run_notebooks.py`). Then update every
  number that README.md and docs/ quote from them.
- [ ] **Step 3: Run** every check of CLAUDE.md. Expected: all pass.
- [ ] **Step 4: Commit** `Accept the vectorized generation: new baseline`.

## Phase 3: Benchmark harness

### Task 13: Vectorized random search

**Files:**
- Modify: `genopt/benchmark/runner.py` (`run_random_search`), `genopt/benchmark/problem.py` (the reference samples in `__post_init__`)
- Test: `tests/test_benchmark.py`

- [ ] **Step 1: Write** `test_random_search_uses_the_budget` (exactly `problem.budget` objective calls, and the same score twice for one seed).
- [ ] **Step 2: Implement:** `SearchSpace(problem.params).random(problem.budget, rng)`, then call the objective once per row with `to_dict`.
- [ ] **Step 3: Run** the full benchmark. Expected: `final` unchanged, `random_search` within its interval. Regenerate
  the baseline, because the random-search values changed.
- [ ] **Step 4: Commit** `Draw the random search reference in one batch`.

## Phase 4: Document the gain

### Task 14: Before and after

**Files:**
- Modify: `docs/benchmark/index.md` (*Speed*, *Memory*), `README.md` (one line), `docs/guides/how-it-works.md` (one
  paragraph on codes and the cache key), `scripts/make_figures.py` (the speed chart shows before and after)

- [ ] **Step 1: Measure on one machine in one session:** check out the pre-plan commit in a worktree
  (`git worktree add ../before 06654e0`), then run `python -m genopt.benchmark --suite quick --no-speed` (warm-up) and
  `python -c "from genopt.benchmark.speed import measure; import json; print(json.dumps(measure(repeats=5)))"`
  three times in each tree, alternating before and after. Keep the best per case.
- [ ] **Step 2: Write the tables** in `docs/benchmark/index.md`. *Speed*: per case, µs per evaluation before → after
  and the factor; drop the "76 µs adds about 8 % to a 1 ms objective" sentence or recompute it. *Memory*: per case,
  `peak_mb` before → after, and the bytes per stored gene (33–79 → 8). Add the CI benchmark job duration before → after
  (GitHub Actions API, the runs of Task 4 Step 3 and of the merge of Task 13).
- [ ] **Step 3: Regenerate** the speed chart with both series, then `mkdocs build --strict && rm -rf site`.
- [ ] **Step 4: Commit** `Document the speed and memory gains`.

## Not in this plan (ask first)

- **Batch objective** (`optimize(..., vectorized=True)` passes an `(n, d)` array): it removes the dict, which is the
  largest cost left at 1 000 d (46 µs per evaluation), and lets NumPy objectives run once per generation. It is a new public
  API, so it needs the maintainer's approval and its own plan.
- **Numba** (option B above).
- **`float32` codes**: half the memory again, but genes would change value. Not proposed.
