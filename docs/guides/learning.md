# Priors and local search, explained

Two ideas save you from tuning genopt:

- **Priors** learn during the run which methods work on your problem.
- **Local searches** fine-tune the numbers of good solutions.

This page explains them with pictures. The exact formulas are in [how it works](how-it-works.md).

## Priors: learning which method works

There are several ways to select parents, cross them and mutate the children, and none is the best for every problem.
Instead of asking you, genopt keeps a **belief** about the success rate $\theta$ of each method and updates it with every
child:

1. **Start.** Any success rate is equally likely: the uniform prior, $\mathrm{Beta}(1, 1)$.
2. **Choose.** Draw one $\theta$ at random from the belief of each method and use the method with the highest.
3. **Learn.** The child beats both parents: one success. Otherwise: one failure. The belief becomes
   $\mathrm{Beta}(1 + \text{successes},\ 1 + \text{failures})$. Go back to step 2.

![Belief about each crossover at three moments of a run](../images/prior_beliefs.png)

A wide curve means "I don't know yet" and a narrow one "I am sure". After 3 generations the crossovers still overlap, so
all of them are used. After 40, the gene pool has succeeded 898 times out of 1460 (62 %) and the best of the others 42 out
of 98 (43 %): the curves barely overlap and the gene pool is chosen almost always.

**Why draw at random instead of taking the best average?** Because a method with little data may be better than it looks.
Three methods, for example:

| Method | Successes | Belief | Chosen |
|---|---:|---|---:|
| A | 3 of 10 | $\mathrm{Beta}(4, 8)$ | 30 % |
| B | 1 of 10 | $\mathrm{Beta}(2, 10)$ | 5 % |
| C | never used | $\mathrm{Beta}(1, 1)$ | 65 % |

C is tried first because it could be great. If it fails a few times, its curve moves to the left and A takes over. No
method is ever discarded, so genopt can change its mind later in the run.

### Each problem learns something different

![How often each method was used on six problems](../images/prior_usage.png)

Each row is a problem of the [benchmark](../benchmark/index.md#problems), and genopt starts every run knowing nothing:

- **`ackley-10d`** uses the gene pool 92 % of the times: each parameter can be improved on its own.
- **`deceptive-trap-40`** hardly uses it (9 %) and prefers to cut at one, two or three points. Its genes only pay off in
  blocks of four neighbours, and the cuts keep neighbours together.
- **`rosenbrock-10d`** is smooth, and its favourite exploration is BFGS, which follows the slope.
- **`onemax-100`** has no numbers and **`zdt1`** has two objectives, so they explore with more children instead of local
  searches.

Selection, crossover, mutation and exploration have one prior each. The exploration prior learns from one result per
generation, not one per child, so it is less certain and its shares are more even.

## Local search: fine-tuning the numbers

Crossover and mutation are good at finding the right region, but slow at reaching its exact bottom, because they move at
random. A local search starts from one good solution and moves downhill. genopt has two:

- **BFGS** measures the slope by moving each number a tiny bit, and learns the curvature to take long steps. It is fast,
  but it needs a slope.
- **MA-ES** drops a cloud of points, moves it towards the best ones, and stretches it in the direction that works. It
  needs more evaluations, but no slope.

![Points evaluated by BFGS and MA-ES on a smooth function and on a stepped one](../images/local_search_paths.png)

In the smooth valley both reach the optimum, BFGS with 156 evaluations and MA-ES with 852. On the steps the ground is flat
around every point: BFGS sees no slope and stops, while MA-ES reaches the optimum in 109. You don't know which kind of
function you have, so the exploration prior tries both and keeps the one that works.

### Inside a run

Each generation, the evaluations that are neither elite nor children go to one method:

```mermaid
flowchart LR
    P[Exploration prior<br/>draws a method] --> R[Random individuals]
    P --> B[BFGS]
    P --> M[MA-ES]
    R --> S{Better than all<br/>the known ones?}
    B --> S
    M --> S
    S -- yes: success --> P
    S -- no: failure --> P
```

- A search starts from the best solution half of the times and from a random one of the population the other half, so it
  doesn't always end in the same optimum.
- It pauses when the evaluations of the generation run out, and continues the next time its method is drawn.
- Its result joins the population, and the next children inherit from it.
- It uses the same budget: there are no extra evaluations.

### What it adds

![Error during the run with and without local searches](../images/local_search_effect.png)

- **Smooth valley.** Without local search no run solves it. With it, 8 of 10 do.
- **Bumpy bowl.** 10 of 10 runs solve it, against none. The merit is of MA-ES, whose cloud is wide enough to ignore the
  small bumps: alone it also solves 10, and BFGS alone only 1.
- **Many deep optima.** It doesn't help: the median error is 0.020 with local search and 0.008 without it. Each search
  falls into the nearest optimum, and those evaluations are lost for the rest of the algorithm.

Over the whole benchmark the gain is clear: [65.6 to 73.6](../benchmark/index.md#version-014-against-013).

*The figures come from real runs
([`scripts/explanation_figures.py`](https://github.com/unaiLopez/genopt/blob/master/scripts/explanation_figures.py)).*
