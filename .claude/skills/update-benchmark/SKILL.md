---
name: update-benchmark
description: Run the genopt benchmark and regenerate its baseline when a change deliberately moves the score. Use when changing optimizer behaviour.
---
- The benchmark is deterministic (no clock): a refactor must give +0.00 on all 103 problems. Any difference is
  a behaviour change; explain it or undo it.
- Compare: `python -m genopt.benchmark --suite full --jobs 4 --compare docs/benchmark/baseline.json` (about
  11 minutes on an idle machine; `--no-speed` to skip timing).
- Regenerate only when the score moves on purpose, in the same commit, with the new score in the message:
  ```bash
  python -m genopt.benchmark --suite full --jobs 4 --output docs/benchmark/baseline.json --markdown docs/benchmark/results.md
  python scripts/make_figures.py --benchmark
  ```
  then update the scores in `README.md` and `docs/benchmark/index.md`.
- Speed depends on the machine; CI allows +50 % (`--speed-tolerance`). Never tune the benchmark to raise the score.
