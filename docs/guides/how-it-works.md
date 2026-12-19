# How it works

Genopt is a genetic algorithm: it evolves a population of candidate solutions, the **individuals**, over
**generations**. Each individual has a **genome**, one **gene** (value) per param, and a **fitness**, the score the
objective gives it.

## The generation loop

```mermaid
flowchart TD
    A[Random initial population<br/>generation 0] --> B[Evaluate the objective<br/>for every individual]
    B --> C[Sort from best to worst]
    C --> D{Stop criterion<br/>satisfied?}
    D -- yes --> R[Results]
    D -- no --> E[Keep the elite]
    E --> F[Select pairs of parents]
    F --> G[Crossover: two children per pair]
    G --> H[Mutation]
    H --> I[Fill up with new random individuals]
    I --> B
```

With a population of $N$ individuals, an elite rate $e$ (`elite_rate`) and a selection rate $s$ (`selection_rate`), every new generation is made of:

| Part | Size | Purpose |
|---|---|---|
| Elite | $\lceil N \cdot e \rceil$ | The best individuals survive unchanged, so the best solution is never lost (with `elite_rate > 0`). |
| Children | $2 \left\lfloor \dfrac{N (1 - e)\  s}{2} \right\rfloor$ | Combine and vary good solutions (exploitation). |
| Random individuals | the rest, up to $N$ | Explore new regions of the search space. |

New random individuals avoid genomes that were already created, so the evaluations are not wasted on duplicates.
Small search spaces still work: after a few attempts a duplicate is accepted.

The optimization stops after the first generation that satisfies a stop criterion: `num_generations`, `timeout`,
`stop_score` or `max_evaluations`. Generation 0 is the initial population, so `num_generations=10` evaluates generations 0 to 9.

## Selection

Selection chooses the pairs of parents, favoring the best individuals.

| `selection_type` | How a pair of parents is chosen |
|---|---|
| `'roulette'` (default) | Random individuals, with a probability that decreases linearly with their rank. |
| `'tournament'` | `tournament_size` random individuals compete: the two best ones are the parents. |
| `'ranking'` | The best individuals are paired in order: 1st with 2nd, 3rd with 4th... |

## Crossover

Crossover combines two parents into two complementary children. With `'two-point'` crossover, for example:

```
cut points:          |           |
parent 1   [a1  a2 | a3  a4  a5 | a6]        child 1   [a1  a2 | b3  b4  b5 | a6]
parent 2   [b1  b2 | b3  b4  b5 | b6]   ->   child 2   [b1  b2 | a3  a4  a5 | b6]
```

| `crossover_type` | Description | Minimum params |
|---|---|---|
| `'sbx'` (default) | Simulated binary crossover on `int` and `float` genes (see below); other genes are swapped at random. | 1 |
| `'one-point'` | One random cut point, segments swapped. | 2 |
| `'two-point'` | Two distinct random cut points. | 3 |
| `'three-point'` | Three distinct random cut points. | 4 |
| `'uniform'` | Every gene comes from a random parent. | 1 |

### Numeric genes in the unit space

`int` and `float` genes are handled in a normalized space: `encode` maps a value to a number in $[0, 1]$ and
`decode` maps it back. The map is linear, or logarithmic for params with `log=True`, so a step of the same size means
the same relative change at any scale. An `int` owns an interval of equal width for every value
(`low .. high + 1`), so every integer is equally likely. Values are clamped to the bounds on decoding.

**SBX** (simulated binary crossover, distribution index $\eta = 15$) creates two children around the mean of the parents'
unit values $u_1, u_2$: with $r$ uniform in $[0, 1]$,

$$
\beta =
\begin{cases}
(2r)^{1/16} & \text{if } r \le 0.5,\\
\left(\dfrac{1}{2(1 - r)}\right)^{1/16} & \text{otherwise,}
\end{cases}
$$

and the children are

$$
c_1 = \frac{(1 + \beta)\  u_1 + (1 - \beta)\  u_2}{2}, \qquad
c_2 = \frac{(1 - \beta)\  u_1 + (1 + \beta)\  u_2}{2},
$$

clipped to $[0, 1]$ and swapped with probability $0.5$. Children are close to the parents when the parents are close, so the
search narrows down on its own as the population converges. Categorical and fixed-list genes are swapped at random.

## Mutation

Each child mutates with probability `prob_mutation`. A mutated categorical or fixed-list gene always takes a
**different** value of its search space. `int` and `float` genes get a **polynomial mutation** (distribution index
$\eta = 20$) in the unit space: mostly small steps (the median step is a few percent of the range) and sometimes a large
jump. With $u \in [0, 1]$ the unit value of the gene and $r$ uniform in $[0, 1]$, the bounded variant of Deb adds a step $\delta$ and clips the result to $[0, 1]$:

$$
\delta =
\begin{cases}
\left(2r + (1 - 2r)(1 - u)^{\eta + 1}\right)^{\frac{1}{\eta + 1}} - 1 & \text{if } r < 0.5,\\
1 - \left(2(1 - r) + 2\left(r - 0.5\right) u^{\eta + 1}\right)^{\frac{1}{\eta + 1}} & \text{otherwise.}
\end{cases}
$$

An `int` that would not change moves to a random neighbour inside its bounds.

| `mutation_type` | Genes changed |
|---|---|
| `'single-gene'` (default) | One random gene. |
| `'multiple-genes'` | Between 1 and $n - 1$ distinct random genes, $n$ being the number of params. |

## Evaluation

The objective is usually the expensive part, so genopt never calls it twice for the same genome:

- Elite individuals and survivors keep their score; they are not evaluated again.
- Duplicated genomes inside a generation are evaluated once.
- The last `cache_size` evaluated genomes (default 100 000, least recently used first out) are remembered, and new
  random individuals avoid them. The memory used is bounded by `cache_size`
  and, whatever the number of genes, by an internal cap of 2 000 000 cached genes in total (about 80 MB): in high
  dimensions the oldest genomes are dropped first, so a 1 000-gene problem remembers at most 2 000 genomes.
- With `cache_size=0` nothing is remembered between generations. Use it for **noisy objectives** (the same genome can
  return different scores); the elite is still not re-evaluated.
- With `max_evaluations`, a generation that produces no new genome to evaluate stops the run
  (`NO NEW SOLUTIONS TO EVALUATE`). This is a heuristic: it usually means a small search space is exhausted, but a
  very small `cache_size` or an unlucky generation can trigger it too.

With `n_jobs` greater than 1 (or `-1` for every core) the evaluations run in parallel with Python's `multiprocessing`.
One pool of processes is created per `optimize()` call and reused by every generation.

## Long runs and memory

Nothing that grows with the number of generations is kept without a bound:

| Structure | Bound |
|---|---|
| Evaluation cache | `cache_size` genomes (default 100 000) and 2 000 000 genes in total. |
| History (`history_dataframe`, `best_per_generation_dataframe`) | 10 000 generations and 1 000 000 genes in total (a 1 000-param problem keeps 1 000 generations). When it is full it keeps one generation out of two, so it always covers the whole run and includes the first and the last generation. |
| Top solutions (`top_solutions_dataframe`) | The 100 best distinct genomes (single objective), kept in a heap. |
| Genealogy (`genealogy`) | Only the ancestors of the individuals still alive and of the reported solutions, at most 100 000 individuals and 1 000 000 genes in total. Above the limit the oldest generations are dropped, so very old lineages are cut short. |
| Pareto archive | About the population size; solutions protected as "best compromise" can make it larger but never beyond twice the population size. |

The genealogy gives every individual an `id`, the ids of its `parents`, its `origin` and its birth `generation`.
Elite survivors keep their id. After each generation, individuals that no living individual or reported solution
descends from are forgotten (every node counts its children, so this only visits what changed).

The work per generation stays proportional to the population, so a run of millions of generations uses a constant
amount of memory.

## Multiple objectives

With several objectives there is no single "best" score, so sorting and survival use Pareto dominance instead.
See [Multi-objective optimization](multi-objective.md).

## Choosing the operator defaults

The defaults were chosen with the benchmark (score per category, higher is better; `quick` has 3 seeds and up to
10 dimensions, `full` is the CI suite):

| Option | quick | full | high-dim. | log-scale | mixed | combin. | multi-obj. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before (random re-draw mutation, one-point) | 3.013 | 2.779 | 0.473 | 3.111 | 2.854 | 4.157 | 1.449 |
| Polynomial mutation + one-point | 3.199 | 3.000 | 0.434 | 3.551 | 3.407 | 4.157 | 1.557 |
| **Polynomial mutation + SBX (default)** | **4.005** | **3.612** | **0.840** | **4.126** | **5.000** | **5.062** | **1.792** |
| SBX, `prob_mutation=0.3` | 3.688 | | | | | | |
| SBX, `prob_mutation=0.05` | 3.915 | | | | | | |

`prob_mutation` stays at $0.1$. SBX costs more optimizer time per evaluation than one-point crossover in high
dimensions (see the speed table in [latest benchmark results](../benchmark/results.md)).
