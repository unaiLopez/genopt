---
name: write-docs
description: How to write genopt docs, formulas, example notebooks and figures. Use when editing README.md, docs/ or examples/.
---
## Text
Short sentences, no repetition, the essentials first. Keep the rigour: every number comes from code or output.
Delete before adding.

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
`docs/benchmark/results.md` is generated: change `genopt/benchmark/report.py`, never the file.
