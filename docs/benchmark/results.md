# genopt benchmark (suite `full`, genopt 0.13.0)

**Score: 65.6 / 100** [64.1, 67.2] — random search 17.3

Anytime score 47.7. $0$ = no better than a random point, every $+12.5$ points is an error $10\times$ smaller, $100$ = solved. Brackets: 95 % bootstrap interval over the seeds.

```text
log-scale         ████████████████████████████████████████  100.0 [100.0, 100.0]   (random search 20.1)
unimodal          █████████████████████████████████████░░░  91.9 [90.8, 92.8]      (random search 40.7)
low-dimensional   ███████████████████████████████░░░░░░░░░  77.6 [74.9, 80.5]      (random search 30.8)
mixed             █████████████████████████████░░░░░░░░░░░  73.5 [65.1, 84.9]      (random search 19.3)
combinatorial     ████████████████████████████░░░░░░░░░░░░  71.1 [65.7, 77.2]      (random search 6.7)
integer           ████████████████████████████░░░░░░░░░░░░  70.4 [66.1, 73.9]      (random search 19.4)
multimodal        ███████████████████████░░░░░░░░░░░░░░░░░  57.3 [55.0, 59.6]      (random search 12.2)
multi-objective   ██████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  25.5 [24.8, 26.3]      (random search 4.6)
high-dimensional  █████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  22.9 [20.9, 24.6]      (random search 1.9)

TOTAL             ██████████████████████████░░░░░░░░░░░░░░  65.6 [64.1, 67.2]      (random search 17.3)
```

## combinatorial (score 71.1 [65.7, 77.2])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| deceptive-trap-40 | 33.0 [15.4, 57.8] | 17.8 | 4.7 |
| knapsack-30 | 39.6 [24.3, 62.2] | 35.6 | 13.8 |
| leading-ones-30 | 100.0 [100.0, 100.0] | 86.4 | 3.8 |
| max-cut-20 | 91.0 [73.1, 100.0] | 77.6 | 10.7 |
| nk-landscape-20 | 31.1 [13.7, 56.8] | 17.8 | 11.7 |
| onemax-100 | 100.0 [100.0, 100.0] | 93.9 | 2.8 |
| onemax-50 | 100.0 [100.0, 100.0] | 100.0 | 4.4 |
| string-matching-20 | 74.4 [48.8, 91.6] | 33.5 | 1.7 |

## high-dimensional (score 22.9 [20.9, 24.6])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| ackley-1000d | 0.2 [0.2, 0.2] | 0.2 | 0.0 |
| ackley-100d | 1.8 [1.6, 2.0] | 1.1 | 0.1 |
| ackley-300d | 0.5 [0.4, 0.5] | 0.3 | 0.1 |
| ellipsoid-1000d | 10.0 [8.1, 12.2] | 7.6 | 2.1 |
| ellipsoid-100d | 62.3 [55.1, 69.1] | 39.5 | 7.2 |
| ellipsoid-300d | 32.6 [30.6, 34.6] | 21.4 | 4.0 |
| onemax-100-bits | 100.0 [100.0, 100.0] | 95.9 | 2.9 |
| onemax-1000-bits | 14.0 [13.8, 14.2] | 8.8 | 0.8 |
| onemax-300-bits | 70.9 [41.8, 100.0] | 33.1 | 1.4 |
| rastrigin-1000d | 2.3 [2.0, 2.5] | 1.8 | 0.4 |
| rastrigin-100d | 9.0 [8.3, 9.8] | 6.4 | 1.5 |
| rastrigin-300d | 4.5 [3.9, 5.2] | 3.3 | 0.9 |
| rosenbrock-1000d | 6.7 [6.4, 7.0] | 5.5 | 1.2 |
| rosenbrock-100d | 34.3 [30.8, 38.3] | 22.6 | 4.8 |
| rosenbrock-300d | 13.8 [12.5, 15.4] | 10.4 | 2.5 |
| sphere-1000d | 4.5 [4.1, 4.8] | 3.4 | 0.7 |
| sphere-100d | 33.4 [26.7, 38.8] | 18.2 | 2.5 |
| sphere-300d | 11.3 [9.5, 13.4] | 7.8 | 1.5 |

## integer (score 70.4 [66.1, 73.9])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| integer-rastrigin-10d | 22.9 [20.7, 25.0] | 16.7 | 5.4 |
| integer-rosenbrock-5d | 88.4 [75.2, 100.0] | 70.8 | 41.7 |
| integer-sphere-10d | 100.0 [100.0, 100.0] | 74.7 | 11.2 |

## log-scale (score 100.0 [100.0, 100.0])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| log-distance-10d | 100.0 [100.0, 100.0] | 70.5 | 13.0 |
| log-hyperparameter-surrogate | 100.0 [100.0, 100.0] | 65.8 | 25.5 |
| log-integer-distance-5d | 100.0 [100.0, 100.0] | 70.2 | 21.8 |

## low-dimensional (score 77.6 [74.9, 80.5])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| beale | 90.2 [80.2, 99.3] | 68.0 | 55.9 |
| branin | 63.8 [53.8, 75.0] | 45.1 | 42.0 |
| cross-in-tray | 85.6 [72.2, 96.3] | 50.4 | 34.3 |
| easom | 76.6 [57.4, 90.5] | 23.1 | 1.1 |
| eggholder | 61.9 [43.4, 78.9] | 29.0 | 15.9 |
| goldstein-price | 97.2 [91.7, 100.0] | 68.9 | 50.8 |
| hartmann-3d | 76.8 [76.8, 76.8] | 58.9 | 27.1 |
| hartmann-6d | 47.8 [29.8, 65.7] | 34.1 | 11.5 |
| himmelblau | 88.4 [80.0, 96.5] | 52.5 | 38.6 |
| holder-table | 60.0 [52.4, 68.1] | 39.4 | 29.6 |
| michalewicz-2d | 100.0 [100.0, 100.0] | 58.7 | 24.5 |
| shubert | 45.9 [36.7, 57.3] | 26.6 | 19.4 |
| six-hump-camel | 91.9 [83.6, 100.0] | 58.0 | 39.8 |
| three-hump-camel | 100.0 [100.0, 100.0] | 66.8 | 40.2 |

## mixed (score 73.5 [65.1, 84.9])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| mixed-hyperparameter-surrogate | 100.0 [100.0, 100.0] | 82.1 | 21.9 |
| mixed-shifted-by-category | 47.0 [30.3, 69.9] | 38.7 | 16.7 |

## multi-objective (score 25.5 [24.8, 26.3])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| bi-objective-knapsack-15 | 100.0 [100.0, 100.0] | 53.3 | 21.2 |
| dtlz1 | 0.3 [0.0, 0.8] | 0.1 | 0.0 |
| dtlz2 | 13.1 [12.9, 13.4] | 16.5 | 2.3 |
| fonseca-fleming | 18.5 [18.0, 19.0] | 13.0 | 6.6 |
| schaffer-n1 | 27.7 [27.2, 28.0] | 19.8 | 15.0 |
| zdt1 | 28.1 [27.9, 28.3] | 20.2 | 0.1 |
| zdt2 | 25.0 [23.5, 25.8] | 16.1 | 0.0 |
| zdt3 | 32.0 [31.2, 32.7] | 19.3 | 0.4 |
| zdt4 | 0.0 [0.0, 0.0] | 0.0 | 0.0 |
| zdt6 | 10.2 [3.5, 17.8] | 3.8 | 0.0 |

## multimodal (score 57.3 [55.0, 59.6])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| ackley-10d | 91.5 [82.2, 97.6] | 37.8 | 1.3 |
| ackley-2d | 72.9 [70.5, 74.7] | 33.9 | 9.7 |
| ackley-30d | 27.8 [16.2, 42.3] | 11.9 | 0.4 |
| griewank-10d | 46.3 [42.7, 50.0] | 34.7 | 11.5 |
| griewank-2d | 46.0 [44.2, 47.9] | 37.0 | 28.5 |
| griewank-30d | 77.1 [64.5, 89.3] | 44.4 | 5.6 |
| levy-10d | 89.1 [72.0, 100.0] | 52.8 | 12.8 |
| levy-2d | 100.0 [100.0, 100.0] | 68.8 | 40.4 |
| levy-30d | 29.5 [24.4, 35.7] | 22.2 | 6.3 |
| rastrigin-10d | 25.6 [20.2, 33.3] | 17.4 | 5.5 |
| rastrigin-2d | 88.6 [74.6, 99.0] | 43.7 | 19.5 |
| rastrigin-30d | 15.7 [14.9, 16.6] | 11.8 | 3.0 |
| schwefel-10d | 34.3 [17.3, 52.3] | 21.1 | 4.7 |
| schwefel-2d | 89.6 [76.3, 100.0] | 45.7 | 23.4 |
| schwefel-30d | 9.8 [9.5, 10.0] | 8.2 | 2.3 |
| styblinski-tang-10d | 70.3 [51.0, 88.4] | 38.6 | 7.1 |
| styblinski-tang-2d | 100.0 [100.0, 100.0] | 60.9 | 34.1 |
| styblinski-tang-30d | 16.6 [14.8, 18.2] | 14.2 | 3.8 |

## unimodal (score 91.9 [90.8, 92.8])

| Problem | genopt final | anytime | random search |
|---|---:|---:|---:|
| bent-cigar-10d | 100.0 [100.0, 100.0] | 68.9 | 13.1 |
| bent-cigar-2d | 100.0 [100.0, 100.0] | 87.7 | 73.3 |
| bent-cigar-30d | 92.0 [80.3, 100.0] | 57.6 | 5.6 |
| discus-10d | 100.0 [100.0, 100.0] | 93.7 | 64.3 |
| discus-2d | 100.0 [100.0, 100.0] | 87.1 | 69.7 |
| discus-30d | 100.0 [100.0, 100.0] | 91.4 | 56.5 |
| dixon-price-10d | 70.7 [68.1, 72.2] | 61.9 | 23.5 |
| dixon-price-2d | 95.2 [90.8, 98.7] | 76.1 | 63.5 |
| dixon-price-30d | 73.5 [72.0, 75.1] | 48.1 | 9.3 |
| ellipsoid-10d | 100.0 [100.0, 100.0] | 78.8 | 28.1 |
| ellipsoid-2d | 100.0 [100.0, 100.0] | 87.7 | 73.3 |
| ellipsoid-30d | 97.6 [92.8, 100.0] | 71.9 | 14.8 |
| rosenbrock-10d | 61.6 [58.7, 63.8] | 52.7 | 25.2 |
| rosenbrock-2d | 78.7 [73.4, 84.0] | 65.8 | 65.7 |
| rosenbrock-30d | 57.5 [56.3, 58.7] | 45.6 | 11.5 |
| sphere-10d | 100.0 [100.0, 100.0] | 67.8 | 11.6 |
| sphere-2d | 100.0 [100.0, 100.0] | 73.8 | 40.0 |
| sphere-30d | 89.4 [80.0, 97.1] | 55.4 | 5.6 |
| step-10d | 100.0 [100.0, 100.0] | 80.4 | 11.3 |
| step-2d | 100.0 [100.0, 100.0] | 100.0 | 100.0 |
| step-30d | 78.2 [56.4, 100.0] | 48.6 | 5.6 |
| sum-of-different-powers-10d | 96.3 [89.0, 100.0] | 81.5 | 28.7 |
| sum-of-different-powers-2d | 100.0 [100.0, 100.0] | 76.4 | 48.0 |
| sum-of-different-powers-30d | 99.5 [98.5, 100.0] | 76.6 | 30.0 |
| zakharov-10d | 90.6 [86.2, 94.5] | 77.0 | 68.6 |
| zakharov-2d | 100.0 [100.0, 100.0] | 76.5 | 51.1 |
| zakharov-30d | 100.0 [100.0, 100.0] | 100.0 | 100.0 |

## Speed

Time genopt spends per evaluation without the objective. `relative` is the overhead in microseconds divided by the calibration time in seconds, comparable between machines: $\text{relative} = \dfrac{\text{overhead}\ (\mu\text{s})}{\text{calibration time}\ (\text{s})}$.

| Case | overhead µs / evaluation | relative |
|---|---:|---:|
| fixed-lists-50 | 33.2 | 471 |
| float-10000d | 1007.0 | 14311 |
| float-1000d | 84.7 | 1204 |
| float-10d | 13.9 | 197 |
| float-30d | 13.5 | 191 |
| long-run | 72.4 | 1028 |
| mixed | 18.2 | 259 |
| multi-objective-2 | 28.4 | 404 |
| multi-objective-3 | 26.7 | 380 |
| geometric mean | 43.2 | 615 |

## Memory

Peak memory allocated during one run of each speed case (`tracemalloc`).

| Case | peak MB |
|---|---:|
| fixed-lists-50 | 12.0 |
| float-10000d | 47.7 |
| float-1000d | 19.5 |
| float-10d | 3.2 |
| float-30d | 5.5 |
| long-run | 45.8 |
| mixed | 5.2 |
| multi-objective-2 | 3.7 |
| multi-objective-3 | 4.0 |
| geometric mean | 9.6 |
