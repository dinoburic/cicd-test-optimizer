# Experimental Methodology (planned)

## Instances

Synthetic test suites of sizes **10, 20, 50, 100 and 500** tests, varied by:

- random seed
- number of distinct environment configurations
- service cost profile (including degree of setup/teardown asymmetry)
- test category distribution

Service catalogues (`src/generator/services.py`):

- **default**: the original notebook catalogue (6 services, 6 categories). At
  most 9 distinct configurations can occur, so large suites collapse to a few
  groups of identical tests.
- **extended**: 11 services (incl. MySQL, MongoDB, Memcached, RabbitMQ,
  Chrome, Firefox) and 8 categories with `one_of` alternatives, giving up to
  41 distinct configurations.

Custom catalogues can be passed to the generator to control the number of
distinct configurations (RQ3). `possible_configurations` reports the maximum
for a given set of categories.

Held-Karp is applied only where computationally feasible (small instances or
instances with few distinct configurations after grouping).

## Grouping

Tests with identical configurations can be merged into one node
(`src/models/grouping.py`) without changing the optimal cost. Optimization
algorithms may run on the grouped matrix; their routes are expanded back to
individual tests with `expand_route`, and costs are reported on the full
matrix. The original and random-order baselines are always evaluated on
individual tests. Whether grouping is used is recorded with every result.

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
