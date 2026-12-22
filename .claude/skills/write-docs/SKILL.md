---
name: write-docs
description: How to write genopt docs, formulas, example notebooks and figures. Use when editing README.md, docs/ or examples/.
---
## Text
Short sentences, no repetition, the essentials first. Keep the rigour: every number comes from code or output.
Delete before adding.

- Check every "because" with a run (switch the cause off and compare), and show a case where the method doesn't help.
- In a table, a difference must match the rounded values next to it.
- Run the code blocks before publishing them.

## Where things go
| Content | Page |
|---|---|
| First steps | `docs/getting-started.md` |
| Ideas explained with figures | `docs/guides/learning.md` |
| Formulas and exact behaviour | `docs/guides/how-it-works.md` |
| Advice, with measurements | `docs/guides/tips.md` |
| Arguments and attributes | `docs/reference/api.md` |
| Changes, upgrading, comparisons between versions | `docs/versions.md` |
| How the benchmark works | `docs/benchmark/index.md` |

Say each thing on one page and link to it from the others. A new page goes in `nav` (`mkdocs.yml`), `docs/index.md` and
the documentation list of `README.md`.

## Links
- `mkdocs build --strict` fails on broken links and anchors inside `docs/`. Nothing checks the ones of `README.md`: check
  them when a heading changes.
- `README.md` needs absolute image URLs for PyPI. They point to `master`, so a branch shows the old images until it is merged.

## Formulas (GitHub renders Markdown before MathJax; `tests/test_docs_math.py` enforces this)
- LaTeX for every formula: `$...$` inline, `$$...$$` on their own lines. Identifiers and values in backticks;
  plain numbers, percentages and units (`95 %`) as text.
- Forbidden: a backslash before ASCII punctuation (`\,` `\%` `\{`: use `\ ` and `\lbrace`), a literal `*` (use
  `\cdot`), spaces just inside `$`, `|` inside math in tables, `$$` inside lists or quotes, custom macros, `align`
  (use `aligned`). A literal dollar is `\$`.

## Notebooks (`examples/`)
- Synthetic data or scikit-learn's built-in datasets, never data files. Saved with their outputs.
- Little text: one idea per Markdown cell. The text must match the outputs exactly.
- Rerun: `BROWSER_PATH=<chrome> python scripts/run_notebooks.py [notebook]`. Don't run anything heavy at the same
  time, or cells time out. CI runs `--check`.
- Add a new notebook to the examples table in `README.md`.

## Figures
`python scripts/make_figures.py` (kaleido, needs `BROWSER_PATH` to point to Chrome) writes `docs/images/`.
The ones of `docs/guides/learning.md` are in `scripts/explanation_figures.py`.
- Draw real runs, never invented data. Use the colours of `genopt/visualization/theme.py`.
- Open every PNG and look at it: cut titles, overlapping labels, panels that show nothing.
- An unchanged figure must give the same file (`git status`).

`docs/benchmark/results.md` is generated: change `genopt/benchmark/report.py`, never the file.
