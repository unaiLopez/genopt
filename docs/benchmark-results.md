# genopt benchmark (suite `full`, genopt 0.11.0)

**Score: 3.612** (anytime 2.406, random search 1.386). Quality is the number of digits of precision, 0 to 8.

**PASS**: score 3.612 vs baseline 2.779 (+0.834, tolerance 0.02).

## combinatorial (score 5.06, change +0.91)

| Problem | genopt final | anytime | random search | vs baseline |
|---|---:|---:|---:|---:|
| deceptive-trap-40 | 0.72 | 0.60 | 0.37 | -0.55 |
| knapsack-30 | 1.84 | 1.65 | 1.11 | +0.08 |
| leading-ones-30 | 8.00 | 3.89 | 0.30 | +0.00 |
| max-cut-20 | 8.00 | 6.79 | 0.86 | +0.00 |
| nk-landscape-20 | 2.53 | 1.58 | 0.94 | +0.04 |
| onemax-100 | 6.11 | 2.38 | 0.23 | +3.24 |
| onemax-50 | 8.00 | 6.39 | 0.35 | +0.00 |
| string-matching-20 | 5.31 | 2.57 | 0.13 | +4.43 |

## high-dimensional (score 0.84, change +0.37)

| Problem | genopt final | anytime | random search | vs baseline |
|---|---:|---:|---:|---:|
| ackley-1000d | 0.01 | 0.01 | 0.00 | +0.00 |
| ackley-100d | 0.08 | 0.05 | 0.01 | +0.02 |
| ackley-300d | 0.02 | 0.02 | 0.01 | +0.00 |
| ellipsoid-1000d | 0.53 | 0.40 | 0.17 | +0.22 |
| ellipsoid-100d | 1.75 | 1.33 | 0.58 | +0.61 |
| ellipsoid-300d | 0.98 | 0.73 | 0.32 | +0.39 |
| onemax-100-bits | 5.90 | 2.22 | 0.24 | +4.30 |
| onemax-1000-bits | 0.25 | 0.18 | 0.06 | +0.08 |
| onemax-300-bits | 0.65 | 0.43 | 0.11 | +0.20 |
| rastrigin-1000d | 0.13 | 0.09 | 0.03 | +0.03 |
| rastrigin-100d | 0.44 | 0.32 | 0.12 | +0.05 |
| rastrigin-300d | 0.24 | 0.17 | 0.07 | +0.03 |
| rosenbrock-1000d | 0.38 | 0.27 | 0.10 | +0.08 |
| rosenbrock-100d | 1.40 | 1.05 | 0.36 | +0.12 |
| rosenbrock-300d | 0.80 | 0.60 | 0.20 | +0.16 |
| sphere-1000d | 0.23 | 0.17 | 0.05 | +0.07 |
| sphere-100d | 0.87 | 0.62 | 0.20 | +0.17 |
| sphere-300d | 0.45 | 0.32 | 0.12 | +0.10 |

## integer (score 3.84, change +0.73)

| Problem | genopt final | anytime | random search | vs baseline |
|---|---:|---:|---:|---:|
| integer-rastrigin-10d | 1.38 | 0.95 | 0.43 | +0.14 |
| integer-rosenbrock-5d | 6.90 | 5.06 | 3.34 | +1.19 |
| integer-sphere-10d | 3.22 | 2.06 | 0.90 | +0.87 |

## log-scale (score 4.13, change +1.02)

| Problem | genopt final | anytime | random search | vs baseline |
|---|---:|---:|---:|---:|
| log-distance-10d | 3.35 | 2.19 | 1.04 | +0.92 |
| log-hyperparameter-surrogate | 4.25 | 2.73 | 2.04 | +0.52 |
| log-integer-distance-5d | 4.77 | 3.05 | 1.75 | +1.61 |

## low-dimensional (score 4.18, change +0.73)

| Problem | genopt final | anytime | random search | vs baseline |
|---|---:|---:|---:|---:|
| beale | 5.79 | 4.64 | 4.47 | +0.68 |
| branin | 4.60 | 3.32 | 3.36 | +0.40 |
| cross-in-tray | 4.74 | 3.13 | 2.75 | +0.48 |
| easom | 0.47 | 0.15 | 0.09 | +0.04 |
| eggholder | 2.95 | 1.60 | 1.28 | +1.51 |
| goldstein-price | 6.09 | 4.60 | 4.07 | +0.98 |
| hartmann-3d | 4.84 | 3.15 | 2.16 | +1.50 |
| hartmann-6d | 2.40 | 1.58 | 0.92 | +0.47 |
| himmelblau | 4.64 | 3.41 | 3.09 | +0.84 |
| holder-table | 4.26 | 2.50 | 2.37 | +0.62 |
| michalewicz-2d | 4.27 | 2.60 | 1.96 | +0.77 |
| shubert | 2.63 | 1.49 | 1.55 | +0.07 |
| six-hump-camel | 5.48 | 3.81 | 3.19 | +1.16 |
| three-hump-camel | 5.39 | 3.67 | 3.21 | +0.67 |

## mixed (score 5.00, change +2.15)

| Problem | genopt final | anytime | random search | vs baseline |
|---|---:|---:|---:|---:|
| mixed-hyperparameter-surrogate | 6.62 | 3.79 | 1.73 | +2.91 |
| mixed-shifted-by-category | 3.38 | 2.14 | 1.38 | +1.39 |

## multi-objective (score 1.79, change +0.34)

| Problem | genopt final | anytime | random search | vs baseline |
|---|---:|---:|---:|---:|
| bi-objective-knapsack-15 | 8.00 | 4.97 | 1.69 | +0.00 |
| dtlz1 | 0.05 | 0.01 | 0.00 | +0.05 |
| dtlz2 | 0.93 | 1.03 | 0.19 | -0.09 |
| fonseca-fleming | 1.37 | 0.86 | 0.53 | +0.13 |
| schaffer-n1 | 2.08 | 1.36 | 1.20 | +0.29 |
| zdt1 | 1.97 | 1.09 | 0.01 | +1.08 |
| zdt2 | 1.57 | 0.67 | 0.00 | +1.07 |
| zdt3 | 1.89 | 1.03 | 0.03 | +0.85 |
| zdt4 | 0.04 | 0.01 | 0.00 | +0.04 |
| zdt6 | 0.01 | 0.00 | 0.00 | +0.01 |

## multimodal (score 2.30, change +0.38)

| Problem | genopt final | anytime | random search | vs baseline |
|---|---:|---:|---:|---:|
| ackley-10d | 0.75 | 0.42 | 0.11 | +0.23 |
| ackley-2d | 2.10 | 1.12 | 0.78 | +0.33 |
| ackley-30d | 0.33 | 0.20 | 0.03 | +0.06 |
| griewank-10d | 2.44 | 1.76 | 0.92 | +0.31 |
| griewank-2d | 2.80 | 2.27 | 2.28 | +0.05 |
| griewank-30d | 1.78 | 1.24 | 0.45 | +0.25 |
| levy-10d | 2.94 | 2.07 | 1.03 | +0.48 |
| levy-2d | 5.32 | 3.51 | 3.24 | +0.83 |
| levy-30d | 1.83 | 1.33 | 0.50 | +0.24 |
| rastrigin-10d | 1.37 | 0.97 | 0.44 | +0.17 |
| rastrigin-2d | 3.87 | 2.24 | 1.56 | +0.95 |
| rastrigin-30d | 0.92 | 0.65 | 0.24 | +0.12 |
| schwefel-10d | 1.73 | 1.03 | 0.37 | +0.41 |
| schwefel-2d | 3.71 | 2.31 | 1.87 | +0.44 |
| schwefel-30d | 0.74 | 0.50 | 0.19 | +0.01 |
| styblinski-tang-10d | 2.61 | 1.59 | 0.57 | +0.82 |
| styblinski-tang-2d | 4.84 | 2.98 | 2.73 | +0.97 |
| styblinski-tang-30d | 1.27 | 0.87 | 0.31 | +0.27 |

## unimodal (score 5.37, change +0.88)

| Problem | genopt final | anytime | random search | vs baseline |
|---|---:|---:|---:|---:|
| bent-cigar-10d | 3.55 | 2.27 | 1.05 | +1.10 |
| bent-cigar-2d | 7.72 | 6.17 | 5.86 | +1.42 |
| bent-cigar-30d | 1.93 | 1.33 | 0.45 | +0.33 |
| discus-10d | 6.88 | 5.99 | 5.15 | +0.74 |
| discus-2d | 7.84 | 6.35 | 5.58 | +1.77 |
| discus-30d | 5.72 | 5.22 | 4.52 | +0.26 |
| dixon-price-10d | 4.50 | 3.32 | 1.88 | +0.55 |
| dixon-price-2d | 6.59 | 5.05 | 5.08 | +1.12 |
| dixon-price-30d | 2.94 | 2.08 | 0.74 | +0.42 |
| ellipsoid-10d | 4.89 | 3.70 | 2.24 | +1.42 |
| ellipsoid-2d | 7.72 | 6.17 | 5.86 | +1.42 |
| ellipsoid-30d | 3.42 | 2.48 | 1.19 | +1.06 |
| rosenbrock-10d | 4.05 | 3.11 | 2.02 | +0.21 |
| rosenbrock-2d | 5.72 | 4.92 | 5.26 | +0.54 |
| rosenbrock-30d | 2.91 | 2.12 | 0.92 | +0.16 |
| sphere-10d | 3.31 | 2.11 | 0.93 | +0.88 |
| sphere-2d | 5.58 | 3.72 | 3.20 | +1.27 |
| sphere-30d | 1.80 | 1.25 | 0.45 | +0.26 |
| step-10d | 8.00 | 4.36 | 0.91 | +1.80 |
| step-2d | 8.00 | 7.83 | 8.00 | +0.00 |
| step-30d | 1.83 | 1.26 | 0.45 | +0.34 |
| sum-of-different-powers-10d | 6.62 | 4.36 | 2.30 | +2.37 |
| sum-of-different-powers-2d | 6.51 | 4.46 | 3.84 | +1.08 |
| sum-of-different-powers-30d | 6.60 | 4.73 | 2.40 | +1.97 |
| zakharov-10d | 6.09 | 5.64 | 5.48 | +0.16 |
| zakharov-2d | 6.39 | 4.67 | 4.09 | +1.08 |
| zakharov-30d | 8.00 | 8.00 | 8.00 | +0.00 |

## Speed

Time genopt spends per evaluation without the objective. `relative` is the overhead in microseconds divided by the calibration time in seconds, comparable between machines.

**PASS**: relative overhead 1108 vs baseline 891 (+24.3 %, tolerance 50%).

| Case | overhead µs / evaluation | relative | change vs baseline |
|---|---:|---:|---:|
| float-10d | 16.7 | 383 | +22.1 % |
| float-30d | 38.5 | 880 | +55.0 % |
| float-1000d | 1088.7 | 24885 | +99.8 % |
| fixed-lists-50 | 44.6 | 1019 | -2.1 % |
| mixed | 21.1 | 481 | +6.2 % |
| multi-objective-2 | 31.2 | 714 | +3.3 % |
| multi-objective-3 | 30.6 | 699 | +13.0 % |
| geometric mean | 48.5 | 1108 | +24.3 % |
