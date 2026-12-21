# genopt benchmark (suite `full`, genopt 0.11.0)

**Score: 45.1 / 100** [44.0, 46.3] — random search 17.3

Anytime score 30.1. $0$ = no better than a random point, every $+12.5$ points is an error $10\times$ smaller, $100$ = solved. Brackets: 95 % bootstrap interval over the seeds.

```text
unimodal          ███████████████████████████░░░░░░░░░░░░░  67.2 [66.6, 67.8]   (random search 40.7)
combinatorial     █████████████████████████░░░░░░░░░░░░░░░  63.3 [58.1, 68.5]   (random search 6.7)
mixed             █████████████████████████░░░░░░░░░░░░░░░  62.5 [55.5, 70.5]   (random search 19.5)
low-dimensional   █████████████████████░░░░░░░░░░░░░░░░░░░  52.3 [50.8, 53.7]   (random search 30.8)
log-scale         █████████████████████░░░░░░░░░░░░░░░░░░░  51.6 [49.4, 53.7]   (random search 20.1)
integer           ███████████████████░░░░░░░░░░░░░░░░░░░░░  48.0 [43.2, 52.1]   (random search 19.4)
multimodal        ███████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  28.7 [28.0, 29.6]   (random search 12.2)
multi-objective   █████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  22.5 [22.2, 22.9]   (random search 4.6)
high-dimensional  ████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  10.3 [8.5, 12.0]    (random search 1.9)

TOTAL             ██████████████████░░░░░░░░░░░░░░░░░░░░░░  45.1 [44.0, 46.3]   (random search 17.3)
```

## combinatorial (score 63.3 [58.1, 68.5])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| deceptive-trap-40 | 9.0 [8.3, 9.6] | 7.4 | 4.7 |
| knapsack-30 | 22.9 [22.0, 23.9] | 20.6 | 13.8 |
| leading-ones-30 | 100.0 [100.0, 100.0] | 48.6 | 3.8 |
| max-cut-20 | 100.0 [100.0, 100.0] | 84.8 | 10.7 |
| nk-landscape-20 | 31.6 [13.9, 57.0] | 19.7 | 11.7 |
| onemax-100 | 76.4 [52.7, 100.0] | 29.8 | 2.8 |
| onemax-50 | 100.0 [100.0, 100.0] | 79.8 | 4.4 |
| string-matching-20 | 66.4 [41.2, 91.6] | 32.2 | 1.7 |

## high-dimensional (score 10.3 [8.5, 12.0])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| ackley-1000d | 0.1 [0.1, 0.1] | 0.1 | 0.0 |
| ackley-100d | 1.0 [0.9, 1.1] | 0.6 | 0.1 |
| ackley-300d | 0.3 [0.3, 0.4] | 0.2 | 0.1 |
| ellipsoid-1000d | 6.8 [6.6, 7.2] | 5.2 | 2.1 |
| ellipsoid-100d | 22.4 [21.1, 23.6] | 16.9 | 7.2 |
| ellipsoid-300d | 12.3 [11.7, 12.9] | 9.2 | 4.0 |
| onemax-100-bits | 68.5 [37.0, 100.0] | 26.0 | 2.9 |
| onemax-1000-bits | 3.3 [3.0, 3.6] | 2.3 | 0.8 |
| onemax-300-bits | 8.1 [7.7, 8.5] | 5.3 | 1.4 |
| rastrigin-1000d | 1.6 [1.5, 1.7] | 1.2 | 0.4 |
| rastrigin-100d | 5.7 [5.5, 5.9] | 4.0 | 1.5 |
| rastrigin-300d | 3.0 [2.8, 3.2] | 2.1 | 0.9 |
| rosenbrock-1000d | 4.9 [4.6, 5.4] | 3.5 | 1.2 |
| rosenbrock-100d | 17.5 [17.0, 17.8] | 13.1 | 4.8 |
| rosenbrock-300d | 10.1 [9.7, 10.7] | 7.4 | 2.5 |
| sphere-1000d | 3.0 [2.7, 3.3] | 2.1 | 0.7 |
| sphere-100d | 10.6 [10.2, 11.0] | 7.7 | 2.5 |
| sphere-300d | 5.8 [5.5, 6.0] | 4.1 | 1.5 |

## integer (score 48.0 [43.2, 52.1])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| integer-rastrigin-10d | 17.3 [16.0, 18.7] | 11.9 | 5.4 |
| integer-rosenbrock-5d | 86.2 [72.1, 100.0] | 63.2 | 41.7 |
| integer-sphere-10d | 40.3 [38.1, 42.4] | 25.7 | 11.2 |

## log-scale (score 51.6 [49.4, 53.7])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| log-distance-10d | 41.9 [39.9, 43.7] | 27.4 | 13.0 |
| log-hyperparameter-surrogate | 53.2 [49.0, 57.5] | 34.1 | 25.5 |
| log-integer-distance-5d | 59.6 [55.2, 64.0] | 38.2 | 21.8 |

## low-dimensional (score 52.3 [50.8, 53.7])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| beale | 72.3 [69.1, 76.3] | 58.0 | 55.9 |
| branin | 57.5 [54.3, 60.9] | 41.5 | 42.0 |
| cross-in-tray | 59.2 [55.5, 62.6] | 39.2 | 34.3 |
| easom | 5.9 [1.7, 11.0] | 1.8 | 1.1 |
| eggholder | 36.8 [26.3, 48.9] | 19.9 | 15.9 |
| goldstein-price | 76.1 [73.6, 78.2] | 57.4 | 50.8 |
| hartmann-3d | 60.5 [57.7, 64.2] | 39.3 | 27.1 |
| hartmann-6d | 30.0 [23.4, 36.5] | 19.8 | 11.5 |
| himmelblau | 58.0 [53.2, 63.9] | 42.6 | 38.6 |
| holder-table | 53.3 [45.7, 59.5] | 31.2 | 29.6 |
| michalewicz-2d | 53.4 [50.0, 56.3] | 32.5 | 24.5 |
| shubert | 32.9 [29.0, 36.7] | 18.6 | 19.4 |
| six-hump-camel | 68.5 [63.8, 73.5] | 47.6 | 39.8 |
| three-hump-camel | 67.3 [60.3, 73.5] | 45.9 | 40.2 |

## mixed (score 62.5 [55.5, 70.5])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| mixed-hyperparameter-surrogate | 82.7 [76.8, 88.7] | 47.4 | 21.7 |
| mixed-shifted-by-category | 42.3 [29.4, 57.1] | 26.8 | 17.3 |

## multi-objective (score 22.5 [22.2, 22.9])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| bi-objective-knapsack-15 | 100.0 [100.0, 100.0] | 62.2 | 21.2 |
| dtlz1 | 0.0 [0.0, 0.0] | 0.0 | 0.0 |
| dtlz2 | 11.4 [11.3, 11.6] | 12.1 | 2.3 |
| fonseca-fleming | 18.2 [17.4, 18.8] | 11.3 | 6.6 |
| schaffer-n1 | 26.0 [25.4, 26.5] | 17.2 | 15.0 |
| zdt1 | 24.1 [23.2, 24.9] | 13.6 | 0.1 |
| zdt2 | 19.8 [18.5, 20.9] | 8.1 | 0.0 |
| zdt3 | 24.3 [21.7, 26.3] | 13.3 | 0.4 |
| zdt4 | 1.5 [0.2, 3.2] | 0.4 | 0.0 |
| zdt6 | 0.1 [0.0, 0.3] | 0.0 | 0.0 |

## multimodal (score 28.7 [28.0, 29.6])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| ackley-10d | 9.4 [9.0, 9.9] | 5.3 | 1.3 |
| ackley-2d | 26.2 [23.1, 30.3] | 14.0 | 9.7 |
| ackley-30d | 4.2 [3.9, 4.5] | 2.5 | 0.4 |
| griewank-10d | 30.5 [30.0, 30.9] | 22.0 | 11.5 |
| griewank-2d | 35.0 [33.3, 36.9] | 28.3 | 28.5 |
| griewank-30d | 22.2 [21.7, 22.8] | 15.6 | 5.6 |
| levy-10d | 36.7 [35.0, 38.6] | 25.9 | 12.8 |
| levy-2d | 66.5 [60.9, 72.6] | 44.1 | 40.4 |
| levy-30d | 23.0 [21.5, 24.3] | 16.6 | 6.3 |
| rastrigin-10d | 17.1 [16.0, 18.3] | 12.1 | 5.5 |
| rastrigin-2d | 48.3 [40.8, 57.0] | 28.0 | 19.5 |
| rastrigin-30d | 11.5 [10.9, 12.1] | 8.2 | 3.0 |
| schwefel-10d | 21.7 [18.2, 25.2] | 12.8 | 4.7 |
| schwefel-2d | 46.4 [41.6, 51.7] | 28.8 | 23.4 |
| schwefel-30d | 9.2 [8.6, 9.9] | 6.3 | 2.3 |
| styblinski-tang-10d | 32.6 [30.2, 35.3] | 19.8 | 7.1 |
| styblinski-tang-2d | 60.5 [54.6, 65.7] | 37.3 | 34.1 |
| styblinski-tang-30d | 15.9 [15.6, 16.3] | 10.9 | 3.8 |

## unimodal (score 67.2 [66.6, 67.8])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| bent-cigar-10d | 44.4 [42.1, 46.5] | 28.5 | 13.1 |
| bent-cigar-2d | 96.5 [92.7, 99.4] | 77.1 | 73.3 |
| bent-cigar-30d | 24.2 [23.1, 25.3] | 16.6 | 5.6 |
| discus-10d | 86.0 [84.6, 87.3] | 74.9 | 64.3 |
| discus-2d | 98.0 [95.8, 99.9] | 79.4 | 69.7 |
| discus-30d | 71.6 [70.4, 72.8] | 65.2 | 56.5 |
| dixon-price-10d | 56.3 [52.9, 60.0] | 41.5 | 23.5 |
| dixon-price-2d | 82.4 [74.9, 89.9] | 63.2 | 63.5 |
| dixon-price-30d | 36.8 [34.5, 38.9] | 26.0 | 9.3 |
| ellipsoid-10d | 61.2 [59.4, 63.4] | 46.3 | 28.1 |
| ellipsoid-2d | 96.5 [92.6, 99.4] | 77.1 | 73.3 |
| ellipsoid-30d | 42.9 [42.0, 43.6] | 31.1 | 14.8 |
| rosenbrock-10d | 50.6 [48.9, 52.4] | 38.9 | 25.2 |
| rosenbrock-2d | 71.5 [66.8, 75.9] | 61.5 | 65.7 |
| rosenbrock-30d | 36.4 [35.6, 37.4] | 26.6 | 11.5 |
| sphere-10d | 41.4 [38.9, 44.0] | 26.3 | 11.6 |
| sphere-2d | 69.8 [66.0, 74.0] | 46.5 | 40.0 |
| sphere-30d | 22.6 [22.1, 23.2] | 15.7 | 5.6 |
| step-10d | 100.0 [100.0, 100.0] | 54.6 | 11.3 |
| step-2d | 100.0 [100.0, 100.0] | 97.9 | 100.0 |
| step-30d | 22.9 [21.3, 24.4] | 15.8 | 5.6 |
| sum-of-different-powers-10d | 82.8 [79.4, 86.3] | 54.5 | 28.7 |
| sum-of-different-powers-2d | 81.3 [75.8, 86.4] | 55.8 | 48.0 |
| sum-of-different-powers-30d | 83.2 [78.9, 87.6] | 59.1 | 30.0 |
| zakharov-10d | 76.1 [74.2, 77.7] | 70.5 | 68.6 |
| zakharov-2d | 79.9 [73.6, 86.5] | 58.4 | 51.1 |
| zakharov-30d | 100.0 [100.0, 100.0] | 100.0 | 100.0 |

## Speed

Time genopt spends per evaluation without the objective. `relative` is the overhead in microseconds divided by the calibration time in seconds, comparable between machines: $\text{relative} = \dfrac{\text{overhead}\ (\mu\text{s})}{\text{calibration time}\ (\text{s})}$.

| Case | overhead µs / evaluation | relative |
|---|---:|---:|
| float-10d | 27.4 | 577 |
| float-30d | 61.7 | 1302 |
| float-1000d | 1756.3 | 37028 |
| fixed-lists-50 | 57.8 | 1219 |
| mixed | 31.1 | 656 |
| multi-objective-2 | 39.7 | 837 |
| multi-objective-3 | 42.4 | 895 |
| float-10000d | 18031.8 | 380159 |
| long-run | 38.7 | 816 |
| geometric mean | 122.7 | 2586 |

## Memory

Peak memory allocated during one run of each speed case (`tracemalloc`).

| Case | peak MB |
|---|---:|
| float-10d | 7.9 |
| float-30d | 16.5 |
| float-1000d | 98.4 |
| fixed-lists-50 | 13.4 |
| mixed | 8.8 |
| multi-objective-2 | 8.7 |
| multi-objective-3 | 9.0 |
| float-10000d | 228.2 |
| long-run | 91.1 |
| geometric mean | 23.8 |
