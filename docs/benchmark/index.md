# Benchmark

`genopt.benchmark` runs the default `GeneticOptimizer` on 103 problems and scores it from 0 to 100. It uses no clock,
so a version always gives the same numbers, and CI fails a pull request whose score drops below the committed
baseline. Latest numbers: [results](results.md).

![Benchmark score of genopt per category](../images/benchmark.png)

**Reading the chart.** Bar: mean score of the category. Whisker: 95 % confidence interval over the seeds. Black
marker: random search with the same budget, the floor to beat. Dots: the individual problems. The amber **ALL** bar
is the mean of the categories, so each category weighs the same.

## Score

A score $s$ means the remaining error is $10^{-s/12.5}$ of a typical random point's: 0 is no better than a random
point, every $+12.5$ points is an error $10\times$ smaller, and 100 is solved (error $10^{-8}$ or exact):

$$
\text{score} = \frac{100}{8} \operatorname{clip}\left(-\log_{10} \text{regret},\ 0,\ 8\right).
$$

With one objective, $f^{\star}$ the optimum and $f_{\text{ref}}$ the median of 1000 random points,

$$
\text{regret} = \frac{f_{\text{best}} - f^{\star}}{f_{\text{ref}} - f^{\star}}.
$$

With several, $\text{regret} = 1 - \mathrm{HV}(\text{found}) / \mathrm{HV}(\text{true front})$, where $\mathrm{HV}$ is
the hypervolume, with objectives normalized by the true front and reference point $1.1$.

The score of a problem is its mean over the seeds, a category is the mean of its problems, and the suite is the mean
of the categories. Equal category weights avoid arbitrary choices (`high-dimensional` has 18 problems, `integer` 3).
Each problem also reports an **anytime** score (the mean after 10 %, 25 %, 50 % and 100 % of the budget) and
**random search** with the same budget; only the suite score is gated.

## Problems

Each problem gets $\operatorname{clip}(1000\  d,\ 2000,\ 20000)$ evaluations for $d$ dimensions, and 10 seeds (5 for
`high-dimensional`, whose runs take seconds).

| Category | Problems |
|---|---|
| `unimodal` (2, 10, 30 d) | sphere, ellipsoid, rosenbrock, zakharov, bent cigar, discus, dixon-price, sum of different powers, step |
| `multimodal` (2, 10, 30 d) | rastrigin, ackley, griewank, schwefel, levy, styblinski-tang |
| `low-dimensional` | branin, six-hump camel, goldstein-price, beale, easom, three-hump camel, himmelblau, cross-in-tray, holder table, eggholder, shubert, michalewicz, hartmann 3D and 6D |
| `integer` | sphere, rastrigin (10 d), rosenbrock (5 d) |
| `mixed` | floats, integers and categoricals; a hyperparameter-like surrogate |
| `combinatorial` | onemax (50, 100), leading ones, deceptive trap, NK landscape ($N=20$, $K=3$), knapsack, max-cut, string matching |
| `high-dimensional` (100, 300, 1000 d) | sphere, ellipsoid, rosenbrock, rastrigin, ackley, onemax |
| `log-scale` | hyperparameter surrogate, float and integer distances in $\log_{10}$ space |
| `multi-objective` | ZDT1–4, ZDT6, DTLZ1–2 (3 objectives), Schaffer N.1, Fonseca-Fleming, bi-objective knapsack |

Optima at the origin are shifted. Each function documents its formula and optimum in
`genopt/benchmark/functions_*.py`; the discrete optima are computed exactly (enumeration or dynamic programming).

## Confidence intervals

The intervals come from a bootstrap over the seeds (`genopt/benchmark/confidence.py`): the seeds of each problem are
resampled 2 000 times with a fixed generator, and the interval is the 2.5 to 97.5 percentile range. They reflect
seed-to-seed variation only, not the choice of problems; categories with few problems (`integer`, `mixed`) have wide
intervals.

The number of seeds comes from a study with 40 seeds per problem (20 for `high-dimensional`): random subsets of
$n$ seeds gave these suite intervals.

| Seeds $n$ | Width (points) | Coverage |
|---:|---:|---:|
| 3 | 3.4 | 0.89 |
| 5 | 2.8 | 0.93 |
| 10 | 2.1 | 0.95 |
| 20 | 1.6 | 0.99 |

10 seeds reach the nominal 95 % coverage; `high-dimensional` reaches 0.96 with 5. The study used version 0.11.

## Speed

The benchmark also measures the time genopt adds per evaluation, without the objective:

$$
\text{overhead} = \frac{t_{\text{wall}} - t_{\text{objective}}}{n_{\text{evals}}}.
$$

Nine cases run sequentially with a trivial objective, best of 3; the suite value is their geometric mean:
`float-10d`, `float-30d`, `float-1000d`, `fixed-lists-50`, `mixed`, `multi-objective-2`, `multi-objective-3`, and two
scale checks. `float-10000d` has a genome of 10 000 genes; `long-run`, a population of 10, runs tens of thousands
of generations, past the history size.
To compare machines, each value is also divided by the time of a fixed calibration workload
(`relative`). CI fails when the relative geometric mean is more than 50 % above the baseline
(`--speed-tolerance`, default 0.5), loose for noisy runners but enough to catch an accidental $O(n^2)$.

![Overhead of genopt per evaluation](../images/benchmark_speed.png)

The axis is logarithmic. With 10 float params genopt adds $30\ \mu\text{s}$ per evaluation, 3 % of an
objective that takes $1\ \text{ms}$.

## Memory

Each speed case also runs once under `tracemalloc`, which records `peak_mb`, the most memory allocated at any
moment of the run. The suite value is the geometric mean. Peaks do not depend on the machine, only on the Python and
NumPy versions, so CI fails when the mean is more than 10 % above the baseline (`--memory-tolerance`, default 0.10).

## Version 0.14 against 0.13

Version 0.14 adds [local searches](../guides/how-it-works.md#exploration), and a prior learns when to use them. No
category gets worse:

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

The anytime score goes from 47.7 to 61.3. Below, the second column covers 48 problems outside the
suite, with 10 seeds: sharp ridges, steps, noise, small neural networks, mixed types and rotated functions.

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

## Version 0.13 against 0.12

Version 0.13 [learns which methods to use](../guides/how-it-works.md#choosing-the-methods) and adds the gene pool
crossover. Score of the full suite, same seeds and budget:

| Configuration | Score |
|---|---:|
| 0.12, default (roulette, SBX, one gene) | 45.4 |
| 0.12, best fixed selection (tournament) | 55.1 |
| 0.13, methods drawn from the uniform prior, without learning | 56.7 |
| **0.13, learned priors** | **65.6** |

- **Long runs.** With $5\times$ the budget (no `high-dimensional`, 3 seeds) the learned priors score 79.5, a fixed
  tournament 79.7 and the 0.12 default 69.5: learning reaches good solutions sooner, not better ones in the end.
- **Rotated problems.** The gene pool treats each gene separately, which suits separable functions. On rotated ones
  (10 d, 8 seeds, outside the suite) the score goes from 27.8 to 34.8 on an ellipsoid and from 19.4 to 94.9 on Ackley
  against the fixed tournament, but falls from 14.7 to 9.2 on Rastrigin. Rosenbrock does not change (55.1 and 54.6).
- **Cost.** Alternating both versions on the same machine, the overhead is $1.4\times$ (geometric mean 29.9 to
  42.2 µs per evaluation) and the peak memory $1.15\times$ (8.4 to 9.6 MB): more children survive, so the genealogy
  keeps more ancestors, within the same bound.

## Version 0.12 against 0.11

Version 0.12 stores [genomes as arrays](../guides/how-it-works.md#genomes-as-arrays) and breeds each generation at
once. Both versions ran alternately on the same machine, three times each, best of 5:

| Case | µs per evaluation | Faster | Peak MB | Smaller |
|---|---:|---:|---:|---:|
| `float-10d` | 28.1 → 7.4 | 3.8× | 7.9 → 3.0 | 2.6× |
| `float-30d` | 59.7 → 9.0 | 6.6× | 16.5 → 4.5 | 3.7× |
| `float-1000d` | 1 666 → 82.8 | 20.1× | 98.4 → 19.7 | 5.0× |
| `float-10000d` | 17 736 → 1 034 | 17.2× | 228 → 55.8 | 4.1× |
| `fixed-lists-50` | 56.6 → 11.8 | 4.8× | 13.4 → 6.6 | 2.0× |
| `mixed` | 31.6 → 8.7 | 3.6× | 8.8 → 3.2 | 2.7× |
| `multi-objective-2` | 39.9 → 17.5 | 2.3× | 8.8 → 3.7 | 2.4× |
| `multi-objective-3` | 41.3 → 16.6 | 2.5× | 8.9 → 4.1 | 2.2× |
| `long-run` | 41.5 → 25.0 | 1.7× | 91.1 → 41.7 | 2.2× |
| **geometric mean** | 122 → 25.3 | **4.8×** | 23.8 → 8.4 | **2.8×** |

With 1000 genes or more, about half of the time left builds the dict that the objective receives.

The search is the same: both versions score 45.0 with 40 seeds. The random numbers are drawn in another order, so a
`random_state` gives a different run than in 0.11.

## Running it

```bash
python -m genopt.benchmark --suite quick                 # up to 10 d, 3 seeds, seconds
python -m genopt.benchmark --suite full --jobs 4 --compare docs/benchmark/baseline.json \
    --output results.json --markdown report.md           # what CI runs
```

`--compare` exits with 1 when the suite score falls more than `--tolerance` (0.25 points) below the baseline or when
the speed or memory gate fails, and marks with `*` the changes whose baseline lies outside the new interval.
`--no-speed` skips the timing and the memory. The JSON is sorted and has no timestamps, so `git diff` shows only real
changes.

When a change moves the score on purpose, regenerate the baseline and the charts in the same pull request:

```bash
python -m genopt.benchmark --suite full --jobs 4 --output docs/benchmark/baseline.json --markdown docs/benchmark/results.md
python scripts/make_figures.py --benchmark
```

To add a problem, write a module-level function in a `functions_*.py`, register its `Problem` in
`genopt/benchmark/catalog.py` (`tests/test_benchmark.py` checks its optimum) and regenerate the baseline.
