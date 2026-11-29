# Project Overview

## Context

Research-oriented project for the *Advanced Algorithms and Data Structures*
course (Faculty of Electrical Engineering, University of Sarajevo).

## Problem

Automated tests in CI/CD pipelines depend on execution environments such as
databases (PostgreSQL, MySQL, MongoDB), caches (Redis, Memcached), message
brokers (Kafka, RabbitMQ), browsers, storage and authentication services.
Starting, stopping and reconfiguring these services adds overhead. Reordering
tests so that consecutive tests share services reduces this overhead without
skipping tests or reducing coverage.

## Scope

In scope:

- Synthetic test-suite and cost-matrix generation
- Baselines, constructive heuristics, local search, a metaheuristic and an
  exact algorithm for the resulting asymmetric TSP path problem
- Reproducible experiments on synthetic instances (10-500 tests)
- Analysis and visualization in Jupyter notebooks

Out of scope (initial phase):

- Test dependencies and ordering constraints (tests are assumed independent)
- Parallel test execution
- Web applications, databases, REST APIs or graphical interfaces
- External optimization solvers (algorithms are implemented manually)

Planned later:

- Docker-based demonstration measuring real setup/teardown times (`demo/`)

## Research Questions

- **RQ1:** How much can environment switching costs be reduced compared to the
  original test execution order?
- **RQ2:** How close are heuristic solutions to the exact optimum, and what are
  their computational costs?
- **RQ3:** How do the number of distinct environment configurations and
  transition cost asymmetry influence algorithm performance?

## Module Responsibilities

| Area | Location |
|------|----------|
| Synthetic instance generation and cost modeling | `src/generator/`, `src/models/` |
| Heuristic and exact optimization algorithms | `src/algorithms/`, `src/utils/` |
| Experimental evaluation and visualization | `experiments/`, `notebooks/` |

## Assumptions and Limitations

- All costs are synthetic, abstract units; results do not represent
  measurements from real CI/CD environments.
- Test execution duration is assumed independent of order and excluded from
  the objective.
- Service costs are additive and independent (no shared startup effects).
