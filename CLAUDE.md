# genopt

Genetic-algorithm optimizer (`genopt/`), its benchmark (`genopt/benchmark/`), plotly figures
(`genopt/visualization/`), docs (`docs/`, MkDocs) and example notebooks (`examples/`).

## Rules
- English in code, docs and commits.
- Minimal code: no deprecated aliases, compatibility shims, test-only methods, dead code, machine-specific paths,
  or comments for tools we don't run (`noqa`, `pragma`).
- No global random state: pass an `np.random.Generator`.
- Concise docs: short sentences, no repetition. Every number in docs or notebooks comes from running code.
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
4. Commit and push to the feature branch.

Skills: `/review-change`, `/cleanup` (periodic sweep), `/write-tests`, `/write-docs` (docs, LaTeX, notebooks,
figures), `/update-benchmark`.
