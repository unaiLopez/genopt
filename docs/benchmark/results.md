# genopt benchmark (suite `full`, genopt 0.14.0)

**Score: 73.6 / 100** [72.1, 75.1] — random search 17.3

Anytime score 61.3. $0$ = no better than a random point, every $+12.5$ points is an error $10\times$ smaller, $100$ = solved. Brackets: 95 % bootstrap interval over the seeds.

```text
log-scale         ████████████████████████████████████████  100.0 [100.0, 100.0]   (random search 20.1)
unimodal          ███████████████████████████████████████░  97.2 [96.9, 97.6]      (random search 40.7)
low-dimensional   █████████████████████████████████████░░░  93.1 [91.0, 95.1]      (random search 30.8)
mixed             ████████████████████████████████░░░░░░░░  80.9 [69.5, 92.5]      (random search 19.3)
combinatorial     ██████████████████████████████░░░░░░░░░░  74.2 [70.0, 78.4]      (random search 6.7)
integer           █████████████████████████████░░░░░░░░░░░  71.9 [67.8, 74.9]      (random search 19.4)
multimodal        ████████████████████████████░░░░░░░░░░░░  69.1 [67.0, 71.4]      (random search 12.2)
high-dimensional  ███████████████████░░░░░░░░░░░░░░░░░░░░░  48.2 [46.3, 49.7]      (random search 1.9)
multi-objective   ███████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  27.7 [27.1, 28.1]      (random search 4.6)

TOTAL             █████████████████████████████░░░░░░░░░░░  73.6 [72.1, 75.1]      (random search 17.3)
```

## combinatorial (score 74.2 [70.0, 78.4])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| deceptive-trap-40 | 15.3 [13.4, 16.8] | 13.6 | 4.7 |
| knapsack-30 | 55.3 [32.8, 77.7] | 52.8 | 13.8 |
| leading-ones-30 | 100.0 [100.0, 100.0] | 95.4 | 3.8 |
| max-cut-20 | 91.0 [73.1, 100.0] | 91.0 | 10.7 |
| nk-landscape-20 | 32.0 [14.5, 57.3] | 26.6 | 11.7 |
| onemax-100 | 100.0 [100.0, 100.0] | 100.0 | 2.8 |
| onemax-50 | 100.0 [100.0, 100.0] | 100.0 | 4.4 |
| string-matching-20 | 100.0 [100.0, 100.0] | 80.2 | 1.7 |

## high-dimensional (score 48.2 [46.3, 49.7])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| ackley-1000d | 0.3 [0.2, 0.4] | 0.2 | 0.0 |
| ackley-100d | 35.7 [31.0, 40.7] | 11.6 | 0.1 |
| ackley-300d | 2.4 [0.8, 4.1] | 0.9 | 0.1 |
| ellipsoid-1000d | 14.3 [10.5, 18.3] | 9.1 | 2.1 |
| ellipsoid-100d | 55.5 [43.0, 67.7] | 37.3 | 7.2 |
| ellipsoid-300d | 29.3 [26.9, 31.7] | 19.5 | 4.0 |
| onemax-100-bits | 100.0 [100.0, 100.0] | 100.0 | 2.9 |
| onemax-1000-bits | 100.0 [100.0, 100.0] | 38.0 | 0.8 |
| onemax-300-bits | 100.0 [100.0, 100.0] | 79.0 | 1.4 |
| rastrigin-1000d | 3.5 [3.0, 4.0] | 2.3 | 0.4 |
| rastrigin-100d | 9.0 [8.1, 10.0] | 6.7 | 1.5 |
| rastrigin-300d | 5.4 [5.2, 5.6] | 4.1 | 0.9 |
| rosenbrock-1000d | 13.5 [10.9, 17.0] | 7.6 | 1.2 |
| rosenbrock-100d | 63.6 [63.1, 63.9] | 46.2 | 4.8 |
| rosenbrock-300d | 51.1 [48.7, 53.6] | 24.7 | 2.5 |
| sphere-1000d | 83.6 [50.8, 100.0] | 23.3 | 0.7 |
| sphere-100d | 100.0 [100.0, 100.0] | 72.6 | 2.5 |
| sphere-300d | 100.0 [100.0, 100.0] | 63.5 | 1.5 |

## integer (score 71.9 [67.8, 74.9])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| integer-rastrigin-10d | 23.9 [21.9, 25.7] | 17.4 | 5.4 |
| integer-rosenbrock-5d | 91.7 [79.8, 100.0] | 80.7 | 41.7 |
| integer-sphere-10d | 100.0 [100.0, 100.0] | 80.0 | 11.2 |

## log-scale (score 100.0 [100.0, 100.0])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| log-distance-10d | 100.0 [100.0, 100.0] | 98.5 | 13.0 |
| log-hyperparameter-surrogate | 100.0 [100.0, 100.0] | 75.1 | 25.5 |
| log-integer-distance-5d | 100.0 [100.0, 100.0] | 81.9 | 21.8 |

## low-dimensional (score 93.1 [91.0, 95.1])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| beale | 100.0 [100.0, 100.0] | 79.7 | 55.9 |
| branin | 100.0 [100.0, 100.0] | 87.0 | 42.0 |
| cross-in-tray | 100.0 [100.0, 100.0] | 78.4 | 34.3 |
| easom | 100.0 [100.0, 100.0] | 77.9 | 1.1 |
| eggholder | 60.7 [36.6, 84.6] | 34.1 | 15.9 |
| goldstein-price | 100.0 [100.0, 100.0] | 85.0 | 50.8 |
| hartmann-3d | 76.8 [76.8, 76.8] | 68.5 | 27.1 |
| hartmann-6d | 65.7 [47.8, 77.6] | 55.3 | 11.5 |
| himmelblau | 100.0 [100.0, 100.0] | 86.8 | 38.6 |
| holder-table | 100.0 [100.0, 100.0] | 75.0 | 29.6 |
| michalewicz-2d | 100.0 [100.0, 100.0] | 80.4 | 24.5 |
| shubert | 100.0 [100.0, 100.0] | 55.9 | 19.4 |
| six-hump-camel | 100.0 [100.0, 100.0] | 83.1 | 39.8 |
| three-hump-camel | 100.0 [100.0, 100.0] | 85.1 | 40.2 |

## mixed (score 80.9 [69.5, 92.5])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| mixed-hyperparameter-surrogate | 100.0 [100.0, 100.0] | 90.1 | 21.9 |
| mixed-shifted-by-category | 61.9 [39.0, 84.9] | 44.5 | 16.7 |

## multi-objective (score 27.7 [27.1, 28.1])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| bi-objective-knapsack-15 | 100.0 [100.0, 100.0] | 69.4 | 21.2 |
| dtlz1 | 1.5 [0.0, 4.1] | 0.5 | 0.0 |
| dtlz2 | 13.3 [12.9, 13.6] | 37.1 | 2.3 |
| fonseca-fleming | 20.6 [19.8, 21.3] | 15.3 | 6.6 |
| schaffer-n1 | 28.8 [28.7, 28.9] | 22.4 | 15.0 |
| zdt1 | 28.2 [28.1, 28.3] | 43.2 | 0.1 |
| zdt2 | 25.7 [25.5, 25.8] | 37.5 | 0.0 |
| zdt3 | 33.1 [33.0, 33.2] | 34.3 | 0.4 |
| zdt4 | 1.4 [0.6, 2.3] | 0.4 | 0.0 |
| zdt6 | 24.1 [19.8, 26.2] | 23.9 | 0.0 |

## multimodal (score 69.1 [67.0, 71.4])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| ackley-10d | 100.0 [100.0, 100.0] | 55.4 | 1.3 |
| ackley-2d | 100.0 [100.0, 100.0] | 55.1 | 9.7 |
| ackley-30d | 100.0 [100.0, 100.0] | 40.0 | 0.4 |
| griewank-10d | 55.8 [49.1, 66.5] | 53.0 | 11.5 |
| griewank-2d | 65.7 [51.9, 81.0] | 42.2 | 28.5 |
| griewank-30d | 100.0 [100.0, 100.0] | 96.8 | 5.6 |
| levy-10d | 93.9 [81.8, 100.0] | 58.9 | 12.8 |
| levy-2d | 100.0 [100.0, 100.0] | 80.3 | 40.4 |
| levy-30d | 65.7 [46.4, 83.9] | 34.2 | 6.3 |
| rastrigin-10d | 22.0 [20.2, 24.0] | 17.5 | 5.5 |
| rastrigin-2d | 100.0 [100.0, 100.0] | 59.2 | 19.5 |
| rastrigin-30d | 13.0 [12.2, 13.8] | 11.0 | 3.0 |
| schwefel-10d | 31.6 [14.0, 56.8] | 24.5 | 4.7 |
| schwefel-2d | 100.0 [100.0, 100.0] | 74.3 | 23.4 |
| schwefel-30d | 9.0 [8.1, 9.9] | 8.1 | 2.3 |
| styblinski-tang-10d | 74.8 [49.6, 91.9] | 61.0 | 7.1 |
| styblinski-tang-2d | 100.0 [100.0, 100.0] | 83.0 | 34.1 |
| styblinski-tang-30d | 12.5 [11.0, 14.4] | 11.6 | 3.8 |

## unimodal (score 97.2 [96.9, 97.6])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| bent-cigar-10d | 100.0 [100.0, 100.0] | 100.0 | 13.1 |
| bent-cigar-2d | 100.0 [100.0, 100.0] | 94.0 | 73.3 |
| bent-cigar-30d | 100.0 [100.0, 100.0] | 100.0 | 5.6 |
| discus-10d | 100.0 [100.0, 100.0] | 100.0 | 64.3 |
| discus-2d | 100.0 [100.0, 100.0] | 93.9 | 69.7 |
| discus-30d | 100.0 [100.0, 100.0] | 98.5 | 56.5 |
| dixon-price-10d | 72.4 [72.4, 72.4] | 67.8 | 23.5 |
| dixon-price-2d | 100.0 [100.0, 100.0] | 90.3 | 63.5 |
| dixon-price-30d | 84.2 [84.2, 84.2] | 75.5 | 9.3 |
| ellipsoid-10d | 100.0 [100.0, 100.0] | 83.4 | 28.1 |
| ellipsoid-2d | 100.0 [100.0, 100.0] | 94.0 | 73.3 |
| ellipsoid-30d | 100.0 [100.0, 100.0] | 72.8 | 14.8 |
| rosenbrock-10d | 95.6 [89.1, 100.0] | 80.9 | 25.2 |
| rosenbrock-2d | 100.0 [100.0, 100.0] | 85.8 | 65.7 |
| rosenbrock-30d | 73.0 [65.3, 82.5] | 60.2 | 11.5 |
| sphere-10d | 100.0 [100.0, 100.0] | 100.0 | 11.6 |
| sphere-2d | 100.0 [100.0, 100.0] | 90.0 | 40.0 |
| sphere-30d | 100.0 [100.0, 100.0] | 97.9 | 5.6 |
| step-10d | 100.0 [100.0, 100.0] | 96.1 | 11.3 |
| step-2d | 100.0 [100.0, 100.0] | 100.0 | 100.0 |
| step-30d | 100.0 [100.0, 100.0] | 72.4 | 5.6 |
| sum-of-different-powers-10d | 100.0 [100.0, 100.0] | 93.9 | 28.7 |
| sum-of-different-powers-2d | 100.0 [100.0, 100.0] | 91.1 | 48.0 |
| sum-of-different-powers-30d | 100.0 [100.0, 100.0] | 89.2 | 30.0 |
| zakharov-10d | 100.0 [100.0, 100.0] | 95.6 | 68.6 |
| zakharov-2d | 100.0 [100.0, 100.0] | 89.6 | 51.1 |
| zakharov-30d | 100.0 [100.0, 100.0] | 100.0 | 100.0 |

## Speed

Time genopt spends per evaluation without the objective. `relative` is the overhead in microseconds divided by the calibration time in seconds, comparable between machines: $\text{relative} = \dfrac{\text{overhead}\ (\mu\text{s})}{\text{calibration time}\ (\text{s})}$.

| Case | overhead µs / evaluation | relative |
|---|---:|---:|
| float-10d | 30.3 | 453 |
| float-30d | 23.7 | 354 |
| float-1000d | 98.6 | 1472 |
| fixed-lists-50 | 62.7 | 937 |
| mixed | 44.8 | 669 |
| multi-objective-2 | 33.7 | 503 |
| multi-objective-3 | 34.0 | 507 |
| float-10000d | 1156.6 | 17272 |
| long-run | 91.4 | 1365 |
| geometric mean | 66.1 | 987 |

## Memory

Peak memory allocated during one run of each speed case (`tracemalloc`).

| Case | peak MB |
|---|---:|
| float-10d | 4.5 |
| float-30d | 6.5 |
| float-1000d | 28.2 |
| fixed-lists-50 | 17.5 |
| mixed | 6.5 |
| multi-objective-2 | 3.9 |
| multi-objective-3 | 4.2 |
| float-10000d | 59.0 |
| long-run | 55.3 |
| geometric mean | 12.0 |
