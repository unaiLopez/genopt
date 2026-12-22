# What's new

What changes in each version, how to upgrade and what the [benchmark](benchmark/index.md) says. Scores go from 0 to 100, with
the same seeds and budget for both versions; times come from the same machine.

## 0.14

- **New:** [local searches](guides/learning.md#local-search-fine-tuning-the-numbers) (BFGS and MA-ES) fine-tune the numbers of
  good solutions, and a prior learns when to use them.
- **Upgrading:** the arguments are the same. The same `random_state` gives a different run, and `genealogy` has a new
  `origin`, `'local search'`.
- **Score:** 65.6 to 73.6. No category gets worse:

| Category | 0.13 | 0.14 | Change |
|---|---:|---:|---:|
| `high-dimensional` | 22.9 | 48.2 | +25.3 |
| `low-dimensional` | 77.6 | 93.1 | +15.5 |
| `multimodal` | 57.3 | 69.1 | +11.8 |
| `mixed` | 73.5 | 80.9 | +7.4 |
| `unimodal` | 91.9 | 97.2 | +5.3 |
| `combinatorial` | 71.1 | 74.2 | +3.1 |
| `multi-objective` | 25.5 | 27.7 | +2.2 |
| `integer` | 70.4 | 71.9 | +1.5 |
| `log-scale` | 100.0 | 100.0 | +0.0 |
| **suite** | **65.6** | **73.6** | **+8.0** |

The anytime score goes from 47.7 to 61.3. Below, the second column covers 48 problems outside the suite, with 10 seeds:
sharp ridges, steps, noise, small neural networks, mixed types and rotated functions.

| Configuration | Suite | Other problems |
|---|---:|---:|
| 0.13 | 65.6 | 52.8 |
| 0.14, only BFGS | 75.5 | 68.1 |
| 0.14, only MA-ES | 70.5 | 68.3 |
| **0.14, both** | **73.6** | **73.4** |

BFGS alone wins in the suite, which has many smooth functions, but not elsewhere: genopt keeps both because it must work
without knowing the problem.

- **Learning.** Drawing the exploration method from the uniform prior, without learning, scores 72.8 in the suite: most of
  the gain comes from the local searches, not from choosing between them.
- **Long runs.** With $5\times$ the budget the other problems go from 59.7 to 81.2 (3 seeds).
- **Small budgets.** With 120 evaluations, a population of 16 and up to 10 parameters (20 seeds), the score goes from 19.2 to
  26.8. Tuning six scikit-learn models with that budget changes little: five tie, and the error of a gradient boosting is 1.3 %
  higher (48 seeds).
- **Worse.** 56 of the 103 problems gain more than one point and 8 lose more than one. The largest losses are
  `deceptive-trap-40` (33.0 to 15.3), `ellipsoid-100d` (62.3 to 55.5) and `styblinski-tang-30d` (16.6 to 12.5).
- **Not solved.** Rastrigin and Schwefel in 30 dimensions stay below 20, and noisy objectives barely improve.
- **Cost.** On the same machine, the overhead is $1.6\times$ (geometric mean 40.3 to 66.1 µs per evaluation) and the peak
  memory $1.25\times$ (9.6 to 12.0 MB), within the same bounds.

## 0.13

- **New:** genopt [learns which selection, crossover and mutation methods to use](guides/learning.md#priors-learning-which-method-works),
  and there is a new crossover, the gene pool.
- **Upgrading:** remove `selection_type`, `crossover_type` and `mutation_type` from `GeneticOptimizer(...)`: they now raise
  `TypeError`. Pass the other arguments by name, because their positions have changed. The same `random_state` gives a
  different run.
- **Upgrading:** a generation can need fewer evaluations, because the children repeat known solutions more often. To compare
  runs, use `max_evaluations` instead of `num_generations`.
- **Score:** 45.4 to 65.6. The best fixed selection scored 55.1, and drawing the methods without learning 56.7.
- **Long runs:** with $5\times$ the budget, learning scores 79.5 and a fixed tournament 79.7: it reaches good solutions
  sooner, not better ones in the end.
- **Cost:** $1.4\times$ the overhead and $1.15\times$ the peak memory.

## 0.12

- **New:** [genomes are stored as arrays](guides/how-it-works.md#genomes-as-arrays) and each generation is bred at once:
  $4.8\times$ faster (122 to 25.3 µs per evaluation) and $2.8\times$ less memory (23.8 to 8.4 MB). With 1000 parameters,
  $20\times$ faster.
- **Upgrading:** the same `random_state` gives a different run.
- **Score:** the same, 45.0 with 40 seeds.
