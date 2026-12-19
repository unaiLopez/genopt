# Benchmark

genopt ships a reproducible benchmark (`genopt.benchmark`) with 103 problems. Every change to the library is judged by
it: CI runs the full suite on every pull request and fails when the score drops below the committed baseline.

The benchmark runs the **default** configuration of `GeneticOptimizer` (`verbose=0`, `random_state=seed`), because that
is what most users run. It makes no use of the clock, so a given version of genopt always produces the same numbers.

## Problems

Each problem gets a budget of objective evaluations that depends on its number of dimensions $d$:

$$
\text{budget} = \operatorname{clip}(1000\, d,\ 2000,\ 20000)
$$

The `high-dimensional` category shows how the default optimizer scales: each run costs seconds (about $0.8$ ms of optimizer
overhead per evaluation at $1\,000$ dimensions), so a problem can set its own number of seeds (`Problem.seeds`, default 10)
and these ones use 5. They add about 5 minutes to the full suite on a 4-core runner (about 11 minutes in total) and are not part of the quick suite.

| Category | Problems |
|---|---|
| `unimodal` (2, 10 and 30 dimensions) | sphere, ellipsoid, rosenbrock, zakharov, bent cigar, discus, dixon-price, sum of different powers, step (plateaus) |
| `multimodal` (2, 10 and 30 dimensions) | rastrigin, ackley, griewank, schwefel, levy, styblinski-tang |
| `low-dimensional` | branin, six-hump camel, goldstein-price, beale, easom, three-hump camel, himmelblau, cross-in-tray, holder table, eggholder, shubert, michalewicz (2D), hartmann (3D and 6D) |
| `integer` | integer sphere (10D, [-100, 100]), integer rastrigin (10D), integer rosenbrock (5D) |
| `mixed` | floats + integers + categoricals with a shift per category; a hyperparameter-like surrogate |
| `combinatorial` (fixed value lists) | onemax (50, 100 bits), leading ones (30), deceptive trap (40 bits, blocks of 4), NK landscape ($N=20$, $K=3$), knapsack (30 items), max-cut (20 nodes), string matching (20 letters) |
| `high-dimensional` (100, 300 and 1 000 dimensions) | sphere, ellipsoid, rosenbrock, rastrigin, ackley and onemax (bits); budget 20 000 evaluations, **5 seeds**, full suite only |
| `log-scale` | hyperparameter surrogate (learning rate in $[10^{-6}, 1]$, regularization in $[10^{-8}, 0.1]$, trees in $[1, 1000]$, all log scale), a 10-dimensional float and a 5-dimensional integer distance in $\log_{10}$ space |
| `multi-objective` | ZDT1, ZDT2, ZDT3, ZDT4, ZDT6, DTLZ1 and DTLZ2 (3 objectives), Schaffer N.1, Fonseca-Fleming, bi-objective knapsack (15 items) |

Functions whose optimum is the origin are shifted by a fixed vector so the optimum is not at the centre of the search
space. Each function documents its formula and optimum in `genopt/benchmark/functions_*.py`. The optimum of the
NK landscape and max-cut is found by exhaustive enumeration, the one of the knapsack by dynamic programming and the front of
the bi-objective knapsack by enumerating its $2^{15}$ subsets (all computed once per process, in about two seconds).

## Metric

Every run is turned into a **score from 0 to 100**, like the benchmarks of language models:

| Score | Meaning |
|---:|---|
| $0$ | no better than a random point (error as large as a typical random point's) |
| $12.5$ | error $10\times$ smaller than a random point's |
| $25$ | error $100\times$ smaller |
| $50$ | error $10^{-4}$ of a random point's |
| $75$ | error $10^{-6}$ |
| $100$ | solved (error $10^{-8}$ or exact) |

Every $+12.5$ points is an error $10\times$ smaller. Random search is **not** 0: it is a random point *chosen as the best of the
whole budget*, which is much better than a typical random point (about $17$ overall). That is why the chart shows a
"random search" marker on every bar: it is the floor genopt has to beat, not the bottom of the scale.

![Benchmark score of genopt per category](images/benchmark.png)

#### How to read the chart

* **Bar**: the mean score of the category (the score of every problem is first averaged over its seeds). The amber **ALL** bar
  is the mean of the categories, so every category weighs the same.
* **Whisker**: the $95\,\%$ confidence interval over the seeds, also printed as `[low, high]` on the right.
* **Black marker**: the score of random search with the same budget, the floor genopt has to beat.
* **Dot**: one problem (its mean over the seeds). The number of dots in a row is the number of problems printed under the
  category name, so the spread inside a group is visible.
* **Top axis**: what the score means. A score $s$ corresponds to a remaining error of $10^{-s/12.5}$ times that of a random point:
  $25$ points is $10^{-2}$, $50$ points is $10^{-4}$ and $100$ points is $10^{-8}$.
* **Dagger †**: the category has fewer than 5 seeds per problem (`high-dimensional` has 3), so its interval is optimistic.

### How it is computed

The score is the **quality** (digits of precision) rescaled (`genopt.benchmark.metrics.to_score`):

$$
\text{score} = 100 \cdot \frac{\min(\text{quality},\, 8)}{8},
\qquad
\text{quality} = \operatorname{clip}\!\left(-\log_{10} \max(\text{regret},\, 10^{-8}),\ 0,\ 8\right).
$$

A regret of $1$ (as bad as a typical random point) is $0$ digits, a regret of $10^{-3}$ is $3$ digits ($37.5$ points) and an exact
solution is $8$ digits ($100$ points). The raw digits stay the stored unit in the JSON; the 0–100 scale and the intervals are
computed when the report is built.

* Single objective, in minimization space:

  $$
  \text{regret} = \frac{f_{\text{best}} - f^{*}}{f_{\text{ref}} - f^{*}}
  $$

  where $f^{*}$ is the optimum and $f_{\text{ref}}$ the median of $1\,000$ random points (seed $0$).
* Multiple objectives, with $\mathrm{HV}$ the hypervolume (the volume dominated by a set of solutions):

  $$
  \text{regret} = 1 - \frac{\mathrm{HV}(\text{found})}{\mathrm{HV}(\text{true front})}
  $$

  The objectives are normalized with the ideal and nadir points of the true front and the hypervolume reference point
  is $1.1$ in every objective.

For every problem and seed (0 to 9 in the full suite, 0 to 2 in the quick suite; 0 to 4 for the high-dimensional problems) the benchmark reports:

* **final**: score of the result returned by `optimize()`;
* **anytime**: mean score after $10\,\%$, $25\,\%$, $50\,\%$ and $100\,\%$ of the budget, which rewards finding good solutions early;
* **random search**: the final score of uniform random search with the same budget and seed, the floor to beat.

The **score of a problem** is the mean over its seeds, the **score of a category** is the mean over its problems, and the
**score of the suite** is the mean of the category scores of the *final* score. Every category has the same weight on
purpose: any other weights would be arbitrary and tempt people to tune the benchmark, and the categories differ a lot in
size (`high-dimensional` has 18 problems, `integer` only 3). The anytime and random search scores are reported too, but
only the suite score is gated. The run may exceed the budget by less than one generation, because genopt checks
`max_evaluations` after each generation.

### Confidence intervals

Every score comes with a **$95\,\%$ confidence interval** (`[low, high]`) from a bootstrap over the seeds
(`genopt/benchmark/confidence.py`): for every problem its seeds are resampled with replacement (independently per
problem), the problem, category and suite scores are recomputed, 2 000 times, and the interval is the $2.5\,\%$ to $97.5\,\%$
percentile range. The generator is `np.random.default_rng(0)`, so the intervals are deterministic and part of the
reproducible output (the JSON stores the final score and the random search score of every seed). A problem with a single
seed has no interval (`—`), one with identical seeds has a zero-width interval.

Read them honestly:

* The interval reflects the **seed-to-seed variation only**. It says nothing about the choice of problems: a different
  set of problems would move the score by more than the interval.
* The `combinatorial`, `integer` and `mixed` categories have few problems (8, 3 and 2), so their intervals are wide
  (several points): read their ranking with caution.

### How many seeds are enough

The number of seeds was chosen with a one-off study: every problem was run with **40 seeds** (20 for `high-dimensional`,
3 760 runs). For each number of seeds $n$, 150 random subsets of $n$ seeds per problem were drawn, the interval of this
document was computed from each subset, and its width and its **coverage** (how often it contains the mean of all the
seeds) were recorded:

| seeds $n$ | width of the suite interval (points) | coverage of the suite interval |
|---:|---:|---:|
| 3 | 3.4 | 0.89 |
| 5 | 2.8 | 0.93 |
| 10 | 2.1 | 0.95 |
| 15 | 1.8 | 0.97 |
| 20 | 1.6 | 0.99 |

With $n = 10$ the interval has the nominal $95\,\%$ coverage and a width of about $\pm 1$ point, narrower than the
differences between most categories; beyond that the width shrinks only like $1/\sqrt{n}$ (the coverage above $10$ is
inflated because the subsets are drawn from only 40 seeds). That is why the full suite uses 10 seeds. For the
`high-dimensional` category, whose runs cost seconds, $n = 3$ covered only $0.81$ of the time while $n = 5$ reaches
$0.96$, so it uses 5 seeds. The mean over all 40 seeds was $45.0$ points, inside the interval of the 10-seed baseline,
which confirms that the published score is not a lucky draw.

## Speed

Accuracy does not show whether a version got slower, so the benchmark also measures the **overhead per evaluation**: the
time genopt itself spends per objective evaluation, excluding the objective (that is the user's cost):

$$
\text{overhead} = \frac{t_{\text{wall}} - t_{\text{objective}}}{n_{\text{evals}}}
$$

where $t_{\text{wall}}$ is the wall time of `optimize()`, $t_{\text{objective}}$ the time spent inside the objective and
$n_{\text{evals}}$ the number of objective calls (in microseconds per evaluation).

$n_{\text{evals}}$ is the real number of objective calls (cache hits are not counted). Seven cases run with the library
defaults, `max_evaluations=10_000`, `random_state=0` and a trivial objective: `float-10d`, `float-30d`,
`float-1000d` (2 000 evaluations),
`fixed-lists-50`, `mixed`, `multi-objective-2` and `multi-objective-3`. Timing follows `timeit` practice: the runs are
sequential (never in the process pool), and each case reports the best of 3 repeats. The suite value is the geometric
mean over the cases. The speed part adds about 10 seconds.

**The committed speed baseline was measured on a development machine, not on the CI runner**, so CI allows up to +50 % overhead (`--speed-tolerance 0.5`, the default). The last CI run was +23.3 % on the geometric mean. To fix it: download the `results.json` of the `benchmark-results` artifact of a CI run, replace the `speed` section of `docs/benchmark/baseline.json` with the `speed` section of that file, commit it, and then tighten the tolerance (for example `--speed-tolerance 0.2`) in the benchmark job of `.github/workflows/ci-cd.yml`.

**Speed numbers depend on the machine** (CPU, Python version, load), so the values in `baseline.json` and
[benchmark-results.md](benchmark-results.md) are only comparable with runs on similar hardware. To compare a laptop
with a CI runner, every number is also given **relative** to a calibration workload (a fixed pure Python + numpy
computation of about 50 ms, best of 5) timed in the same process:

$$
\text{relative} = \frac{\text{overhead (}\mu\text{s)}}{\text{calibration time (s)}}.
$$

A machine that is twice as slow makes both the overhead and the calibration twice as long, so `relative`
stays about the same.

![Overhead of genopt per evaluation](images/benchmark_speed.png)

Each dot is the time genopt spends per evaluation in one case, **excluding your objective**. The axis is logarithmic because the
$1\,000$-parameter case is about $50\times$ slower than the rest: equal distances mean equal ratios. The dashed line is the
geometric mean ($76\ \mu\text{s}$ here): with an objective that takes $1\ \text{ms}$, genopt adds
$76\ \mu\text{s} / 1\,000\ \mu\text{s} \approx 8\,\%$. With `--compare`, a hollow marker shows the baseline and the change is
printed next to each row (amber when the case is more than $10\,\%$ slower).

`--compare` also gates the speed: the run fails when the geometric mean of `relative` is more than `--speed-tolerance`
($0.5$, i.e. $50\,\%$) above the baseline. That is loose enough for the noise of shared CI runners and tight enough to catch
an accidental $O(n^2)$. `--no-speed` skips the measurement.

## Running it

```bash
pip install -e .
python -m genopt.benchmark --suite quick                      # about 10 seconds with --jobs 4: problems with up to 10 dimensions, 3 seeds
python -m genopt.benchmark --suite full --jobs 4              # every problem, 10 seeds, in 4 processes
python -m genopt.benchmark --suite full --jobs 4 --figure benchmark.html   # also the accuracy chart (--speed-figure for the speed chart)
python -m genopt.benchmark --suite full --jobs 4 --compare docs/benchmark/baseline.json \
    --output results.json --markdown report.md                # compare with the baseline
```

`--compare` exits with code 1 when the suite score falls more than `--tolerance` points below the baseline (0.25 points by default,
about the noise of 10 seeds; the gate ignores the intervals). The markdown report starts with the score and a text barplot of the categories
(highest first, with the change in points against the baseline), then one table per category and a PASS / FAIL line.
A change is marked `*` when the baseline score lies outside the new 95 % interval (only if the baseline has per-seed
data; older baselines are compared by their means). `--figure benchmark.html` and `--speed-figure speed.html` write the accuracy and speed charts (needs `pip install genopt[plot]`). The report ends with the speed table. The JSON has sorted keys, rounded numbers and no timestamps, so `git diff` of two
baselines shows only real changes.

## CI

The `benchmark` job of `.github/workflows/ci-cd.yml` runs after the tests on every pull request and push to master.
It compares the full suite with `docs/benchmark/baseline.json`, writes the report to the job summary and uploads
`results.json` as an artifact. A release is only published when the benchmark passes.

## Updating the baseline

When a change improves the benchmark (or worsens it on purpose), regenerate the baseline and commit it in the same pull
request, with the new scores in the commit message:

```bash
python -m genopt.benchmark --suite full --jobs 4 --output docs/benchmark/baseline.json --markdown docs/benchmark-results.md
```

Then regenerate both charts with `python docs/scripts/make_figures.py --benchmark` (`docs/images/benchmark.png` and `benchmark_speed.png`). The latest results are in [benchmark-results.md](benchmark-results.md).

## Adding a problem

Write a module level function (or a callable class) so the objective can be pickled, build a `Problem` in the
corresponding `functions_*.py` and add it to `genopt/benchmark/catalog.py`. `tests/test_benchmark.py` checks that its
known optimum is reached by the objective. Then regenerate the baseline.
