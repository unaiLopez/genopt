# genopt

Genetic-algorithm optimizer (`genopt/`), its benchmark (`genopt/benchmark/`), plotly figures
(`genopt/visualization/`), docs (`docs/`, MkDocs) and example notebooks (`examples/`).

## Rules
- English in code, docs and commits.
- Readable code comes first, also before short code. One idea per line, up to 120 characters: name the intermediate
  values instead of nesting calls. No nested comprehensions or conditional expressions, no `a, b = f(x), g(y)`, and a
  loop or an `if` instead of a dense comprehension. Split a function that does several things.
- Minimal code: no deprecated aliases, compatibility shims, test-only methods, dead code, machine-specific paths,
  or comments for tools we don't run (`noqa`, `pragma`).
- No global random state: pass an `np.random.Generator`.
- A seed gives the same run on any CPU: no BLAS or LAPACK (`@`, `np.dot`, `np.linalg`) and no `np.log`, `np.exp` or `**`
  on float arrays in the search. Use element-wise operations and Python's `math`.
- Nothing to tune: prefer a method that genopt learns to use over a new parameter.
- Concise docs: short sentences, no repetition. Every number in docs or notebooks comes from running code.
- Working files (plans, specs, experiments) stay out of the repo, whatever a skill says: MkDocs publishes all of `docs/`.
- A user-visible change updates `README.md`, `docs/` and the affected notebooks in the same commit.

## Every change
1. Make the change. A bug fix comes with a regression test (`/write-tests`).
2. Review the diff (`/review-change`).
3. Run the checks:
   ```bash
   python -m pytest tests -q
   python -m pyflakes genopt tests scripts
   mkdocs build --strict && rm -rf site
   python -m genopt.benchmark --suite full --jobs 4 --compare docs/benchmark/baseline.json  # if genopt/ changed
   python scripts/run_notebooks.py --check     # if a notebook, or a behaviour one shows, changed
   ```
   They are independent, but run the benchmark and the notebooks alone: load distorts the timings and times out cells.
4. Commit and push to the feature branch. Open or merge a pull request only when asked, each time.

## Periodic cleanup
Every few features and before each release, run `/cleanup`:
1. List dead, deprecated, duplicated or test-only code, and docs that nobody needs.
2. Write a plan and wait for approval before deleting anything.
3. Delete, then check that behaviour is identical: the benchmark gives +0.00 on every problem and the notebooks
   don't change.
4. Remove every mention of what was deleted from `README.md` and `docs/`.

Skills: `/review-change`, `/cleanup` (periodic sweep), `/write-tests`, `/write-docs` (docs, LaTeX, notebooks,
figures), `/update-benchmark` (try an idea, measure it and regenerate the baseline).
