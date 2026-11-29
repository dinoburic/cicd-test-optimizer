# Experimental Methodology (planned)

## Instances

Synthetic test suites of sizes **10, 20, 50, 100 and 500** tests, varied by:

- random seed
- number of distinct environment configurations
- service cost profile (including degree of setup/teardown asymmetry)
- test category distribution

Held-Karp is applied only where computationally feasible (small instances or
instances with few distinct configurations after grouping).

## Algorithms

Original order, random order, Nearest Neighbour, 2-opt (asymmetric), Or-opt,
Simulated Annealing, Held-Karp.

## Metrics

- Total environment switching cost
- Percentage improvement over the original order:
  `100 * (C_original - C_algorithm) / C_original`
- Optimality gap relative to Held-Karp (where available):
  `100 * (C_algorithm - C_optimal) / C_optimal`
- Algorithm execution time (wall-clock)
- Stability across random seeds (mean, standard deviation, min/max)

## Reproducibility

- Every random component (generation, random baseline, SA) takes an explicit
  seed.
- Experiment configurations (sizes, seeds, profiles) are recorded with results.
- Repeated runs per configuration; aggregate statistics are reported.

## Reporting Rules

- Results are produced only by running the benchmark code; no values are
  entered manually.
- Synthetic results are reported as such and are not presented as
  measurements from real CI/CD environments.
- Timing measurements report hardware and Python version.
