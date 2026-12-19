# genopt benchmark (suite `full`, genopt 0.11.0)

**Score: 45.2 / 100** [44.0, 46.3] — random search 17.3

Anytime score 30.1. $0$ = no better than a random point, every $+12.5$ points is an error $10\times$ smaller, $100$ = solved. Brackets: 95 % bootstrap interval over the seeds.

```text
unimodal          ███████████████████████████░░░░░░░░░░░░░  67.2 [66.6, 67.8]   (random search 40.7)
combinatorial     █████████████████████████░░░░░░░░░░░░░░░  63.3 [58.1, 68.5]   (random search 6.7)
mixed             █████████████████████████░░░░░░░░░░░░░░░  62.5 [55.6, 70.3]   (random search 19.5)
low-dimensional   █████████████████████░░░░░░░░░░░░░░░░░░░  52.3 [50.8, 53.7]   (random search 30.8)
log-scale         █████████████████████░░░░░░░░░░░░░░░░░░░  51.6 [49.5, 53.8]   (random search 20.1)
integer           ███████████████████░░░░░░░░░░░░░░░░░░░░░  48.0 [42.9, 52.1]   (random search 19.4)
multimodal        ███████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  28.7 [28.0, 29.5]   (random search 12.2)
multi-objective   █████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  22.5 [22.2, 22.9]   (random search 4.6)
high-dimensional  ████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  10.5 [7.6, 12.1]    (random search 1.9)

TOTAL             ██████████████████░░░░░░░░░░░░░░░░░░░░░░  45.2 [44.0, 46.3]   (random search 17.3)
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

## high-dimensional (score 10.5 [7.6, 12.1])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| ackley-1000d | 0.1 [0.1, 0.1] | 0.1 | 0.0 |
| ackley-100d | 1.0 [0.8, 1.2] | 0.6 | 0.1 |
| ackley-300d | 0.3 [0.3, 0.3] | 0.2 | 0.1 |
| ellipsoid-1000d | 6.6 [6.5, 6.8] | 5.0 | 2.2 |
| ellipsoid-100d | 21.9 [20.3, 24.2] | 16.6 | 7.3 |
| ellipsoid-300d | 12.3 [11.8, 12.9] | 9.1 | 4.0 |
| onemax-100-bits | 73.7 [21.2, 100.0] | 27.7 | 3.0 |
| onemax-1000-bits | 3.2 [2.8, 3.6] | 2.3 | 0.7 |
| onemax-300-bits | 8.1 [7.7, 8.4] | 5.4 | 1.3 |
| rastrigin-1000d | 1.6 [1.5, 1.8] | 1.1 | 0.4 |
| rastrigin-100d | 5.5 [5.5, 5.6] | 4.0 | 1.5 |
| rastrigin-300d | 3.0 [2.8, 3.4] | 2.1 | 0.9 |
| rosenbrock-1000d | 4.7 [4.6, 4.9] | 3.4 | 1.2 |
| rosenbrock-100d | 17.5 [16.7, 17.9] | 13.1 | 4.5 |
| rosenbrock-300d | 10.0 [9.6, 10.6] | 7.5 | 2.5 |
| sphere-1000d | 2.9 [2.5, 3.2] | 2.1 | 0.7 |
| sphere-100d | 10.9 [10.7, 11.1] | 7.8 | 2.5 |
| sphere-300d | 5.6 [5.4, 5.9] | 4.0 | 1.4 |

## integer (score 48.0 [42.9, 52.1])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| integer-rastrigin-10d | 17.3 [16.0, 18.7] | 11.9 | 5.4 |
| integer-rosenbrock-5d | 86.2 [72.1, 100.0] | 63.2 | 41.7 |
| integer-sphere-10d | 40.3 [38.0, 42.4] | 25.7 | 11.2 |

## log-scale (score 51.6 [49.5, 53.8])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| log-distance-10d | 41.9 [40.0, 43.7] | 27.4 | 13.0 |
| log-hyperparameter-surrogate | 53.2 [49.1, 57.7] | 34.1 | 25.5 |
| log-integer-distance-5d | 59.6 [55.4, 63.9] | 38.2 | 21.8 |

## low-dimensional (score 52.3 [50.8, 53.7])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| beale | 72.3 [69.0, 76.3] | 58.0 | 55.9 |
| branin | 57.5 [54.5, 60.8] | 41.5 | 42.0 |
| cross-in-tray | 59.2 [55.4, 62.5] | 39.2 | 34.3 |
| easom | 5.9 [1.8, 10.6] | 1.8 | 1.1 |
| eggholder | 36.8 [26.5, 48.5] | 19.9 | 15.9 |
| goldstein-price | 76.1 [73.8, 78.2] | 57.4 | 50.8 |
| hartmann-3d | 60.5 [57.6, 64.1] | 39.3 | 27.1 |
| hartmann-6d | 30.0 [23.8, 36.1] | 19.8 | 11.5 |
| himmelblau | 58.0 [53.3, 64.3] | 42.6 | 38.6 |
| holder-table | 53.3 [46.0, 59.3] | 31.2 | 29.6 |
| michalewicz-2d | 53.4 [50.0, 56.2] | 32.5 | 24.5 |
| shubert | 32.9 [29.1, 36.5] | 18.6 | 19.4 |
| six-hump-camel | 68.5 [63.8, 73.3] | 47.6 | 39.8 |
| three-hump-camel | 67.3 [60.9, 73.3] | 45.9 | 40.2 |

## mixed (score 62.5 [55.6, 70.3])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| mixed-hyperparameter-surrogate | 82.7 [76.5, 88.6] | 47.4 | 21.7 |
| mixed-shifted-by-category | 42.3 [30.2, 56.0] | 26.8 | 17.3 |

## multi-objective (score 22.5 [22.2, 22.9])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| bi-objective-knapsack-15 | 100.0 [100.0, 100.0] | 62.2 | 21.2 |
| dtlz1 | 0.0 [0.0, 0.0] | 0.0 | 0.0 |
| dtlz2 | 11.4 [11.3, 11.6] | 12.1 | 2.3 |
| fonseca-fleming | 18.2 [17.4, 18.9] | 11.3 | 6.6 |
| schaffer-n1 | 26.0 [25.4, 26.6] | 17.2 | 15.0 |
| zdt1 | 24.1 [23.1, 24.9] | 13.6 | 0.1 |
| zdt2 | 19.8 [18.4, 21.0] | 8.1 | 0.0 |
| zdt3 | 24.3 [21.7, 26.3] | 13.3 | 0.4 |
| zdt4 | 1.5 [0.2, 3.2] | 0.4 | 0.0 |
| zdt6 | 0.1 [0.0, 0.3] | 0.0 | 0.0 |

## multimodal (score 28.7 [28.0, 29.5])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| ackley-10d | 9.4 [9.0, 9.9] | 5.3 | 1.3 |
| ackley-2d | 26.2 [23.0, 30.0] | 14.0 | 9.7 |
| ackley-30d | 4.2 [3.8, 4.5] | 2.5 | 0.4 |
| griewank-10d | 30.5 [30.0, 30.9] | 22.0 | 11.5 |
| griewank-2d | 35.0 [33.4, 36.8] | 28.3 | 28.5 |
| griewank-30d | 22.2 [21.8, 22.8] | 15.6 | 5.6 |
| levy-10d | 36.7 [34.9, 38.5] | 25.9 | 12.8 |
| levy-2d | 66.5 [60.8, 72.7] | 44.1 | 40.4 |
| levy-30d | 23.0 [21.5, 24.3] | 16.6 | 6.3 |
| rastrigin-10d | 17.1 [16.0, 18.3] | 12.1 | 5.5 |
| rastrigin-2d | 48.3 [40.2, 57.0] | 28.0 | 19.5 |
| rastrigin-30d | 11.5 [10.9, 12.1] | 8.2 | 3.0 |
| schwefel-10d | 21.7 [18.1, 25.1] | 12.8 | 4.7 |
| schwefel-2d | 46.4 [41.7, 51.7] | 28.8 | 23.4 |
| schwefel-30d | 9.2 [8.6, 9.8] | 6.3 | 2.3 |
| styblinski-tang-10d | 32.6 [30.2, 35.3] | 19.8 | 7.1 |
| styblinski-tang-2d | 60.5 [54.8, 65.5] | 37.3 | 34.1 |
| styblinski-tang-30d | 15.9 [15.6, 16.3] | 10.9 | 3.8 |

## unimodal (score 67.2 [66.6, 67.8])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| bent-cigar-10d | 44.4 [42.1, 46.5] | 28.5 | 13.1 |
| bent-cigar-2d | 96.5 [92.6, 99.5] | 77.1 | 73.3 |
| bent-cigar-30d | 24.2 [23.2, 25.2] | 16.6 | 5.6 |
| discus-10d | 86.0 [84.6, 87.3] | 74.9 | 64.3 |
| discus-2d | 98.0 [95.8, 99.5] | 79.4 | 69.7 |
| discus-30d | 71.6 [70.4, 72.9] | 65.2 | 56.5 |
| dixon-price-10d | 56.3 [52.8, 59.8] | 41.5 | 23.5 |
| dixon-price-2d | 82.4 [74.9, 90.2] | 63.2 | 63.5 |
| dixon-price-30d | 36.8 [34.7, 38.8] | 26.0 | 9.3 |
| ellipsoid-10d | 61.2 [59.3, 63.2] | 46.3 | 28.1 |
| ellipsoid-2d | 96.5 [92.6, 99.4] | 77.1 | 73.3 |
| ellipsoid-30d | 42.9 [42.0, 43.6] | 31.1 | 14.8 |
| rosenbrock-10d | 50.6 [48.9, 52.3] | 38.9 | 25.2 |
| rosenbrock-2d | 71.5 [66.7, 76.0] | 61.5 | 65.7 |
| rosenbrock-30d | 36.4 [35.6, 37.6] | 26.6 | 11.5 |
| sphere-10d | 41.4 [38.9, 43.9] | 26.3 | 11.6 |
| sphere-2d | 69.8 [65.9, 73.9] | 46.5 | 40.0 |
| sphere-30d | 22.6 [22.0, 23.1] | 15.7 | 5.6 |
| step-10d | 100.0 [100.0, 100.0] | 54.6 | 11.3 |
| step-2d | 100.0 [100.0, 100.0] | 97.9 | 100.0 |
| step-30d | 22.9 [21.4, 24.4] | 15.8 | 5.6 |
| sum-of-different-powers-10d | 82.8 [79.5, 86.1] | 54.5 | 28.7 |
| sum-of-different-powers-2d | 81.3 [75.9, 86.6] | 55.8 | 48.0 |
| sum-of-different-powers-30d | 83.2 [79.2, 87.2] | 59.1 | 30.0 |
| zakharov-10d | 76.1 [74.2, 77.8] | 70.5 | 68.6 |
| zakharov-2d | 79.9 [73.5, 86.5] | 58.4 | 51.1 |
| zakharov-30d | 100.0 [100.0, 100.0] | 100.0 | 100.0 |

## Speed

Time genopt spends per evaluation without the objective. `relative` is the overhead in microseconds divided by the calibration time in seconds, comparable between machines: $\text{relative} = \dfrac{\text{overhead}\ (\mu\text{s})}{\text{calibration time}\ (\text{s})}$.

| Case | overhead µs / evaluation | relative |
|---|---:|---:|
| fixed-lists-50 | 70.6 | 1230 |
| float-1000d | 1609.6 | 28038 |
| float-10d | 28.5 | 497 |
| float-30d | 60.7 | 1057 |
| mixed | 36.1 | 630 |
| multi-objective-2 | 46.5 | 810 |
| multi-objective-3 | 45.5 | 792 |
| geometric mean | 76.3 | 1329 |
