---
name: update-benchmark
description: Try an idea that changes the optimizer, measure it with the genopt benchmark and regenerate the baseline. Use when changing optimizer behaviour.
---
## Try an idea
Keep the experiments outside the repo, next to a copy of the current `genopt/` to compare with.

1. Screen with few seeds and a sample of problems. Confirm the survivors with the full suite.
2. Accept it only if the suite score rises, no category clearly falls, **and** the gain repeats on problems outside the
   suite (rotated, noisy, stepped, mixed). The suite has many smooth functions: BFGS alone won there and lost outside.
3. Try other budgets too: about 100 evaluations with a small population, and 5 times the default.
4. Switch off each part (ablation). A part that adds nothing goes away.
5. One problem that falls may be noise: repeat it with 40 seeds before explaining it. Never choose the seeds.
6. Time both versions alternately on the same idle machine.
7. Report what gets worse and what it costs, not only the gain.

## Compare
- The benchmark is deterministic (no clock): a refactor must give +0.00 on all 103 problems. Any difference is
  a behaviour change; explain it or undo it.
- `python -m genopt.benchmark --suite full --jobs 4 --compare docs/benchmark/baseline.json` (about 10 minutes on 4 idle
  cores; `--no-speed` skips the timing).
- Speed depends on the machine; CI allows +50 % (`--speed-tolerance`). Never tune the benchmark to raise the score.

## Regenerate
Only when the score moves on purpose, in the same commit, with the new score in the message:

```bash
python -m genopt.benchmark --suite full --jobs 4 --output docs/benchmark/baseline.json --markdown docs/benchmark/results.md
python -m tests.test_reproducibility --update
python scripts/make_figures.py
python scripts/run_notebooks.py
```

Then:
- Bump `__version__` and add the version to `docs/versions.md`: what is new, how to upgrade, score per category, what
  gets worse and the cost.
- Update the score and the overhead in `README.md`, and the overhead in `docs/benchmark/index.md` ("Speed").
- Read the new outputs of the notebooks and correct their text.
- Check the numbers in `docs/guides/learning.md` and `docs/guides/tips.md`: they also depend on the optimizer.
