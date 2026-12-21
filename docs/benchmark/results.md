# genopt benchmark (suite `full`, genopt 0.12.0)

**Score: 45.4 / 100** [44.4, 46.6] — random search 17.3

Anytime score 30.1. $0$ = no better than a random point, every $+12.5$ points is an error $10\times$ smaller, $100$ = solved. Brackets: 95 % bootstrap interval over the seeds.

```text
unimodal          ███████████████████████████░░░░░░░░░░░░░  68.0 [67.4, 68.6]   (random search 40.7)
combinatorial     ██████████████████████████░░░░░░░░░░░░░░  64.3 [58.4, 70.2]   (random search 6.7)
mixed             █████████████████████████░░░░░░░░░░░░░░░  63.1 [58.3, 68.8]   (random search 19.3)
low-dimensional   █████████████████████░░░░░░░░░░░░░░░░░░░  53.0 [51.2, 54.6]   (random search 30.8)
log-scale         █████████████████████░░░░░░░░░░░░░░░░░░░  52.7 [50.7, 54.7]   (random search 20.1)
integer           ██████████████████░░░░░░░░░░░░░░░░░░░░░░  46.2 [41.3, 50.6]   (random search 19.4)
multimodal        ████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░  29.6 [28.7, 30.5]   (random search 12.2)
multi-objective   █████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  22.0 [21.6, 22.3]   (random search 4.6)
high-dimensional  ████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  10.2 [8.4, 11.9]    (random search 1.9)

TOTAL             ██████████████████░░░░░░░░░░░░░░░░░░░░░░  45.4 [44.4, 46.6]   (random search 17.3)
```

## combinatorial (score 64.3 [58.4, 70.2])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| deceptive-trap-40 | 8.4 [7.7, 9.0] | 7.4 | 4.7 |
| knapsack-30 | 46.7 [24.5, 69.8] | 36.4 | 13.8 |
| leading-ones-30 | 100.0 [100.0, 100.0] | 47.1 | 3.8 |
| max-cut-20 | 100.0 [100.0, 100.0] | 88.8 | 10.7 |
| nk-landscape-20 | 33.1 [15.6, 57.8] | 20.7 | 11.7 |
| onemax-100 | 68.5 [44.9, 92.1] | 28.1 | 2.8 |
| onemax-50 | 100.0 [100.0, 100.0] | 77.8 | 4.4 |
| string-matching-20 | 57.6 [32.0, 83.2] | 23.6 | 1.7 |

## high-dimensional (score 10.2 [8.4, 11.9])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| ackley-1000d | 0.1 [0.1, 0.1] | 0.1 | 0.0 |
| ackley-100d | 0.9 [0.8, 1.0] | 0.6 | 0.1 |
| ackley-300d | 0.3 [0.3, 0.4] | 0.2 | 0.1 |
| ellipsoid-1000d | 6.9 [6.6, 7.2] | 5.2 | 2.1 |
| ellipsoid-100d | 22.7 [22.3, 23.2] | 17.0 | 7.2 |
| ellipsoid-300d | 13.0 [12.6, 13.5] | 9.9 | 4.0 |
| onemax-100-bits | 68.5 [37.0, 100.0] | 26.5 | 2.9 |
| onemax-1000-bits | 3.4 [3.3, 3.4] | 2.4 | 0.8 |
| onemax-300-bits | 7.9 [7.5, 8.5] | 5.3 | 1.4 |
| rastrigin-1000d | 1.5 [1.4, 1.5] | 1.1 | 0.4 |
| rastrigin-100d | 5.4 [5.2, 5.7] | 3.8 | 1.5 |
| rastrigin-300d | 3.1 [2.9, 3.2] | 2.1 | 0.9 |
| rosenbrock-1000d | 4.9 [4.5, 5.2] | 3.5 | 1.2 |
| rosenbrock-100d | 17.0 [16.1, 18.0] | 12.9 | 4.8 |
| rosenbrock-300d | 9.6 [9.0, 10.3] | 7.1 | 2.5 |
| sphere-1000d | 2.8 [2.6, 2.9] | 2.0 | 0.7 |
| sphere-100d | 9.5 [9.0, 10.0] | 7.0 | 2.5 |
| sphere-300d | 5.7 [5.3, 6.0] | 4.1 | 1.5 |

## integer (score 46.2 [41.3, 50.6])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| integer-rastrigin-10d | 16.4 [15.5, 17.3] | 11.4 | 5.4 |
| integer-rosenbrock-5d | 83.3 [68.4, 96.7] | 61.0 | 41.7 |
| integer-sphere-10d | 38.7 [35.9, 41.4] | 25.0 | 11.2 |

## log-scale (score 52.7 [50.7, 54.7])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| log-distance-10d | 42.3 [39.8, 44.9] | 27.1 | 13.0 |
| log-hyperparameter-surrogate | 57.1 [54.1, 60.4] | 34.9 | 25.5 |
| log-integer-distance-5d | 58.7 [54.3, 63.1] | 37.4 | 21.8 |

## low-dimensional (score 53.0 [51.2, 54.6])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| beale | 79.5 [71.7, 87.5] | 61.0 | 55.9 |
| branin | 62.1 [55.2, 69.8] | 42.4 | 42.0 |
| cross-in-tray | 60.3 [55.0, 66.0] | 38.4 | 34.3 |
| easom | 10.2 [5.2, 15.6] | 3.4 | 1.1 |
| eggholder | 35.5 [25.9, 46.6] | 19.8 | 15.9 |
| goldstein-price | 75.7 [70.5, 81.6] | 55.5 | 50.8 |
| hartmann-3d | 57.6 [55.2, 60.3] | 37.2 | 27.1 |
| hartmann-6d | 24.2 [17.8, 31.9] | 16.8 | 11.5 |
| himmelblau | 60.7 [55.1, 67.2] | 41.2 | 38.6 |
| holder-table | 50.0 [45.2, 54.7] | 32.9 | 29.6 |
| michalewicz-2d | 58.2 [51.7, 66.4] | 34.0 | 24.5 |
| shubert | 33.2 [27.2, 39.6] | 20.8 | 19.4 |
| six-hump-camel | 68.5 [61.3, 75.9] | 47.3 | 39.8 |
| three-hump-camel | 66.1 [63.5, 68.8] | 45.4 | 40.2 |

## mixed (score 63.1 [58.3, 68.8])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| mixed-hyperparameter-surrogate | 91.6 [86.0, 96.6] | 51.0 | 21.9 |
| mixed-shifted-by-category | 34.7 [26.8, 44.4] | 24.7 | 16.7 |

## multi-objective (score 22.0 [21.6, 22.3])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| bi-objective-knapsack-15 | 100.0 [100.0, 100.0] | 57.6 | 21.2 |
| dtlz1 | 0.1 [0.0, 0.3] | 0.0 | 0.0 |
| dtlz2 | 11.4 [11.2, 11.6] | 12.6 | 2.3 |
| fonseca-fleming | 17.3 [16.5, 17.9] | 11.1 | 6.6 |
| schaffer-n1 | 26.0 [25.5, 26.5] | 17.4 | 15.0 |
| zdt1 | 23.5 [22.8, 24.4] | 13.4 | 0.1 |
| zdt2 | 19.0 [15.6, 21.1] | 8.0 | 0.0 |
| zdt3 | 21.9 [20.1, 23.5] | 11.9 | 0.4 |
| zdt4 | 0.4 [0.0, 0.9] | 0.1 | 0.0 |
| zdt6 | 0.1 [0.0, 0.2] | 0.0 | 0.0 |

## multimodal (score 29.6 [28.7, 30.5])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| ackley-10d | 9.5 [8.9, 10.0] | 5.0 | 1.3 |
| ackley-2d | 25.4 [22.9, 27.9] | 14.2 | 9.7 |
| ackley-30d | 4.1 [3.9, 4.4] | 2.4 | 0.4 |
| griewank-10d | 31.0 [30.7, 31.2] | 23.3 | 11.5 |
| griewank-2d | 38.9 [36.0, 41.7] | 29.3 | 28.5 |
| griewank-30d | 23.2 [21.9, 24.6] | 15.9 | 5.6 |
| levy-10d | 37.4 [34.6, 39.9] | 26.0 | 12.8 |
| levy-2d | 74.1 [65.8, 83.2] | 43.9 | 40.4 |
| levy-30d | 22.3 [21.2, 23.3] | 16.3 | 6.3 |
| rastrigin-10d | 16.7 [16.1, 17.4] | 11.8 | 5.5 |
| rastrigin-2d | 44.5 [38.8, 52.1] | 26.2 | 19.5 |
| rastrigin-30d | 10.7 [10.3, 11.2] | 8.0 | 3.0 |
| schwefel-10d | 19.3 [16.9, 22.2] | 12.2 | 4.7 |
| schwefel-2d | 52.6 [46.6, 59.4] | 31.3 | 23.4 |
| schwefel-30d | 9.2 [8.5, 9.8] | 6.5 | 2.3 |
| styblinski-tang-10d | 34.6 [32.2, 37.5] | 20.3 | 7.1 |
| styblinski-tang-2d | 62.1 [56.2, 67.6] | 37.6 | 34.1 |
| styblinski-tang-30d | 17.2 [16.1, 18.3] | 11.4 | 3.8 |

## unimodal (score 68.0 [67.4, 68.6])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| bent-cigar-10d | 46.8 [44.5, 48.9] | 29.1 | 13.1 |
| bent-cigar-2d | 96.8 [94.7, 98.8] | 75.9 | 73.3 |
| bent-cigar-30d | 24.0 [23.2, 24.8] | 16.9 | 5.6 |
| discus-10d | 86.2 [83.9, 88.6] | 74.9 | 64.3 |
| discus-2d | 95.2 [91.4, 98.6] | 78.7 | 69.7 |
| discus-30d | 71.5 [70.6, 72.4] | 65.2 | 56.5 |
| dixon-price-10d | 59.7 [57.5, 61.7] | 41.2 | 23.5 |
| dixon-price-2d | 85.8 [79.5, 91.6] | 65.6 | 63.5 |
| dixon-price-30d | 37.3 [35.2, 39.3] | 26.1 | 9.3 |
| ellipsoid-10d | 63.2 [61.2, 65.3] | 45.9 | 28.1 |
| ellipsoid-2d | 96.8 [94.7, 98.8] | 75.9 | 73.3 |
| ellipsoid-30d | 41.1 [39.4, 42.8] | 30.9 | 14.8 |
| rosenbrock-10d | 51.9 [50.1, 53.5] | 39.6 | 25.2 |
| rosenbrock-2d | 76.5 [73.5, 79.4] | 62.9 | 65.7 |
| rosenbrock-30d | 37.0 [35.9, 38.2] | 26.7 | 11.5 |
| sphere-10d | 40.5 [37.7, 43.4] | 26.1 | 11.6 |
| sphere-2d | 75.2 [69.2, 82.6] | 48.9 | 40.0 |
| sphere-30d | 23.6 [22.1, 25.2] | 16.1 | 5.6 |
| step-10d | 100.0 [100.0, 100.0] | 58.5 | 11.3 |
| step-2d | 100.0 [100.0, 100.0] | 100.0 | 100.0 |
| step-30d | 21.1 [19.1, 23.8] | 15.4 | 5.6 |
| sum-of-different-powers-10d | 80.2 [75.3, 85.3] | 52.7 | 28.7 |
| sum-of-different-powers-2d | 86.4 [81.7, 91.4] | 56.4 | 48.0 |
| sum-of-different-powers-30d | 82.2 [78.8, 85.8] | 59.3 | 30.0 |
| zakharov-10d | 75.6 [74.3, 77.0] | 70.5 | 68.6 |
| zakharov-2d | 81.6 [75.7, 88.2] | 58.7 | 51.1 |
| zakharov-30d | 100.0 [100.0, 100.0] | 100.0 | 100.0 |

## Speed

Time genopt spends per evaluation without the objective. `relative` is the overhead in microseconds divided by the calibration time in seconds, comparable between machines: $\text{relative} = \dfrac{\text{overhead}\ (\mu\text{s})}{\text{calibration time}\ (\text{s})}$.

| Case | overhead µs / evaluation | relative |
|---|---:|---:|
| float-10d | 7.6 | 158 |
| float-30d | 8.7 | 181 |
| float-1000d | 79.9 | 1666 |
| fixed-lists-50 | 12.0 | 250 |
| mixed | 10.0 | 208 |
| multi-objective-2 | 26.4 | 550 |
| multi-objective-3 | 24.7 | 514 |
| float-10000d | 1151.1 | 23996 |
| long-run | 25.3 | 527 |
| geometric mean | 28.4 | 591 |

## Memory

Peak memory allocated during one run of each speed case (`tracemalloc`).

| Case | peak MB |
|---|---:|
| float-10d | 3.0 |
| float-30d | 4.5 |
| float-1000d | 19.7 |
| fixed-lists-50 | 6.6 |
| mixed | 3.2 |
| multi-objective-2 | 3.7 |
| multi-objective-3 | 4.0 |
| float-10000d | 55.8 |
| long-run | 41.7 |
| geometric mean | 8.3 |
