# How it works

A genetic algorithm evolves a **population** of candidate solutions (individuals) over **generations**. Each
individual has one **gene** per parameter and a **fitness**: the score the objective gives it.

```mermaid
flowchart TD
    A[Random population<br/>generation 0] --> B[Evaluate new individuals]
    B --> C[Sort best to worst]
    C --> D{Stop?}
    D -- yes --> R[Results]
    D -- no --> E[Keep the elite]
    E --> P[Draw the methods]
    P --> F[Select parents]
    F --> G[Crossover]
    G --> H[Mutation]
    H --> I[Fill with random individuals]
    I --> B
    B -. which children beat their parents .-> P
```

With population size $N$, elite rate $e$ (`elite_rate`) and selection rate $s$ (`selection_rate`), each new
generation holds:

| Part | Size | Role |
|---|---|---|
| Elite | $\lceil N \cdot e \rceil$ | The best survive unchanged, so the best solution is never lost. |
| Children | $2 \left\lfloor \dfrac{N (1 - e)\  s}{2} \right\rfloor$ | Refine good solutions. |
| Random | the rest, up to $N$ | Explore. New random individuals avoid genomes already seen. |

The run stops after the first generation that meets a stop criterion. Generation 0 is the initial population, so
`num_generations=10` runs generations 0 to 9.

## Choosing the methods

There is nothing to choose: genopt has several methods for each step and learns during the run which ones work best. The
success rate $\theta$ of every method starts with the same **uniform prior**, and each child bred with the method updates
it:

$$
\theta \sim \mathrm{Beta}(1 + \text{successes},\ 1 + \text{failures}).
$$

A child is a success when it is a new genome better than both its parents (with several objectives, when it dominates
them). For each pair of parents, genopt draws one $\theta$ per method and uses the method with the highest (Thompson
sampling). Good methods are used more and more, and the others are still tried from time to time. Selection, crossover and
mutation learn separately, and every `optimize()` starts again from the uniform prior.

## Selection

| Method | A pair of parents is |
|---|---|
| Roulette | drawn at random, with a probability that decreases linearly with rank. |
| Tournament | the two best of `tournament_size` random individuals. |
| Ranking | consecutive in rank: 1st with 2nd, 3rd with 4th... |

## Crossover

Each pair of parents makes two children.

| Method | How | Minimum parameters |
|---|---|---|
| SBX | Simulated binary crossover on numbers (below); other genes swapped at random. | 1 |
| Gene pool | Each gene from a random individual of the best 20 %, plus noise on numbers (below). | 1 |
| One, two or three points | Cut at 1, 2 or 3 random points and swap the segments. | 2, 3, 4 |
| Uniform | Each gene from a random parent. | 1 |

Numeric genes are handled in a **unit space**: each value is mapped linearly (or logarithmically with `log=True`)
to $u \in [0, 1]$, and back with clamping to the bounds. Each integer owns an interval of equal width, so all are
equally likely.

**SBX** (distribution index $\eta = 15$) places the children around the parents $u_1, u_2$. With $r$ uniform in
$[0, 1]$:

$$
\beta =
\begin{cases}
(2r)^{1/16} & \text{if } r \le 0.5,\\
\left(\dfrac{1}{2(1 - r)}\right)^{1/16} & \text{otherwise,}
\end{cases}
\qquad
c_{1,2} = \frac{(1 \pm \beta)\  u_1 + (1 \mp \beta)\  u_2}{2},
$$

clipped to $[0, 1]$ and swapped with probability $0.5$. Close parents give close children, so the search narrows
as the population converges.

**Gene pool** adds Gaussian noise to each numeric gene, with half the standard deviation $\sigma$ of that gene among the
best 20 %: $c = u + 0.5\ \sigma\ z$ with $z \sim \mathcal{N}(0, 1)$, clipped to $[0, 1]$. It learns where the good values of
each gene are, and the noise shrinks as they agree. The genealogy records the selected pair as the parents, although the
genes come from the whole pool.

## Mutation

Each child mutates with probability `prob_mutation`: one gene, or between 1 and $n - 1$ genes. A categorical or list gene takes a different value. A numeric gene gets Deb's bounded
**polynomial mutation** ($\eta = 20$): mostly small steps, sometimes a large jump. With $u$ the gene's unit value:

$$
\delta =
\begin{cases}
\left(2r + (1 - 2r)(1 - u)^{\eta + 1}\right)^{\frac{1}{\eta + 1}} - 1 & \text{if } r < 0.5,\\
1 - \left(2(1 - r) + 2\left(r - 0.5\right) u^{\eta + 1}\right)^{\frac{1}{\eta + 1}} & \text{otherwise,}
\end{cases}
$$

and the new value is $u + \delta$, clipped to $[0, 1]$. An integer that would not change moves to a neighbour.

## Evaluation

The objective is usually the expensive part, so a genome is never evaluated twice:

- The elite keeps its score, and duplicates within a generation are evaluated once.
- The last `cache_size` genomes (default 100 000) are cached. `cache_size=0` disables the cache, for noisy
  objectives.
- With `max_evaluations`, a generation with nothing new to evaluate stops the run (`NO NEW SOLUTIONS TO EVALUATE`),
  usually because a small search space is exhausted.
- `n_jobs > 1` evaluates in parallel with one process pool per `optimize()` call.

## Genomes as arrays

A genome is stored as a row of numbers, 8 bytes per gene: the value of a float or an integer, or the position in its
list of any other value. Selection, crossover and mutation work on the matrix of a whole generation, and the bytes of
a row identify the genome in the cache. The objective still receives a dict with the original values.

The results of a `random_state` do not depend on the NumPy version or on the vector instructions of the CPU:
logarithms and powers use Python's `math`.

## Memory

Nothing grows without a bound, so the memory stays constant over millions of generations:

| Structure | Bound |
|---|---|
| Cache | `cache_size` genomes and 2 000 000 genes (32 MB at most with the default size). |
| History tables | 10 000 generations and 1 000 000 genes. When full, every other generation is dropped (first and last kept). |
| `top_solutions_dataframe` | The 100 best distinct solutions. |
| `genealogy` | Ancestors of living and reported individuals only, up to 100 000 individuals and 1 000 000 genes (62 MB at most); the oldest are dropped first. |
| Pareto archive | At most twice the population size. |

## Several objectives

Sorting and survival use Pareto dominance: see [multi-objective optimization](multi-objective.md).

The methods and the defaults were chosen with the [benchmark](../benchmark/index.md#version-013-against-012).
