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

With a population of `N` individuals, every new generation is made of:

| Part | Size | Purpose |
|---|---|---|
| Elite | `ceil(N * elite_rate)` | The best individuals survive unchanged, so the best solution is never lost (with `elite_rate > 0`). |
| Children | `2 * floor(N * (1 - elite_rate) * selection_rate / 2)` | Combine and vary good solutions (exploitation). |
| Random individuals | the rest, up to `N` | Explore new regions of the search space. |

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
| `'one-point'` (default) | One random cut point, segments swapped. | 2 |
| `'two-point'` | Two distinct random cut points. | 3 |
| `'three-point'` | Three distinct random cut points. | 4 |
| `'uniform'` | Every gene comes from a random parent. | 1 |

## Mutation

Each child mutates with probability `prob_mutation`. A mutated gene always takes a **different** value from its
search space: a new value of the list, a new integer or choice in the range, or a new float in the range.

| `mutation_type` | Genes changed |
|---|---|
| `'single-gene'` (default) | One random gene. |
| `'multiple-genes'` | Between 1 and `n - 1` distinct random genes, `n` being the number of params. |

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

## Multiple objectives

With several objectives there is no single "best" score, so sorting and survival use Pareto dominance instead.
See [Multi-objective optimization](multi-objective.md).
