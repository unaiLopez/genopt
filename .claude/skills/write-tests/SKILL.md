---
name: write-tests
description: Conventions for writing and running genopt tests. Use when adding a feature, fixing a bug or touching tests/.
---
- Every bug fix gets a regression test that fails before the fix.
- Test through the public API (`GeneticOptimizer`, `Parameters`, `Results`, `Visualizer`) when possible. Test
  internals only for bounds hard to reach from outside (memory caps, genealogy pruning).
- Deterministic: always `random_state=` or `np.random.default_rng(seed)`. No clock, no `time.sleep`.
- Small and fast: few individuals and generations. Find the slow ones with `--durations=10`. To wait less, run two halves
  of the files at the same time.
- Assert exact values when the run is deterministic; assert properties (bounds, types, no duplicates) otherwise.
- Numeric code: also test NaN, infinite, huge and tiny scores, flat functions and optima on the bounds, with warnings as errors.
- `tests/data/golden_runs.json` holds fingerprints of whole runs. If they change without wanting to, it is a bug. After a
  deliberate change: `python -m tests.test_reproducibility --update`.
- No test-only hooks in the library, no `sys.path` hacks: run `pip install -e ".[dev]"` and `python -m pytest tests -q`.
- `tests/test_readme.py` runs the README quickstart; `tests/test_docs_math.py` checks the math of every Markdown
  file and notebook.
- CI runs Python 3.10 to 3.14, plus the oldest supported numpy and pandas on 3.10: no syntax or APIs newer than that.
