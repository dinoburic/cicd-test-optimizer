# cicd-test-optimizer

Optimization of automated test execution order in CI/CD pipelines by
minimizing environment switching costs, modeled as an asymmetric Traveling
Salesman Problem (ATSP).

Research project for the *Advanced Algorithms and Data Structures* course,
Faculty of Electrical Engineering, University of Sarajevo.

> **Status:** generator, all algorithms, benchmarks and the Docker demo are
> implemented. See [`demo/README.md`](demo/README.md) for the real-infrastructure
> demonstration.

## Problem

CI/CD tests often require services such as PostgreSQL, MySQL, Redis, Kafka,
browsers, storage or authentication. Switching between tests with different
requirements means tearing down and setting up services. Example:

| Test | Services |
|------|----------|
| A | PostgreSQL, Redis |
| B | MySQL, Redis |
| C | PostgreSQL, Kafka |

Going from A to B stops PostgreSQL and starts MySQL, while Redis stays up.
Reordering tests reduces such transitions **without skipping any test**.

## Model

- Nodes: tests (or groups of tests with identical configurations), plus a
  fixed **START** node representing an empty environment.
- Edge cost `c(i, j)`: teardown costs of services in `i` but not in `j`, plus
  setup costs of services in `j` but not in `i`.
- Setup and teardown costs differ, so the cost matrix is **asymmetric**.
- Objective: minimum-cost **open Hamiltonian path** starting at START (no
  return to START).

See [`docs/mathematical_model.md`](docs/mathematical_model.md).

## Objectives

- Quantify cost reduction compared to the original execution order (RQ1)
- Compare heuristic solutions with the exact optimum and their runtimes (RQ2)
- Study the influence of configuration diversity and cost asymmetry (RQ3)

## Planned Algorithms

| Category | Algorithm |
|----------|-----------|
| Baseline | Original order, random order |
| Constructive heuristic | Nearest Neighbour |
| Local search | 2-opt (asymmetric-aware), Or-opt |
| Metaheuristic | Simulated Annealing |
| Exact | Held-Karp dynamic programming (small instances) |

All algorithms are implemented manually and share the same cost matrix
representation and route format.

## Repository Structure

```text
cicd-test-optimizer/
├── src/
│   ├── generator/              # service catalogue, synthetic instance generation
│   ├── models/                 # test case model, asymmetric cost matrix
│   ├── algorithms/             # baselines, NN, 2-opt, Or-opt, SA, Held-Karp
│   └── utils/                  # route cost and validation helpers
├── notebooks/                  # original generator prototype, demos, analysis
├── experiments/                # benchmark runner, metrics, plotting
├── datasets/{synthetic,real}/  # instance data
├── results/{figures,tables}/   # generated outputs (git-ignored)
├── tests/                      # pytest test suite
├── demo/                       # Docker demo: measured costs, real test runs
├── docs/                       # overview, model, methodology
├── main.py
└── requirements.txt
```

## Setup

Requires **Python 3.11+**.

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run tests and notebooks from the repository root:

```bash
pytest
jupyter notebook
```

## Documentation

- [Project overview](docs/project_overview.md)
- [Mathematical model](docs/mathematical_model.md)
- [Experimental methodology](docs/experimental_methodology.md)

## Notes

Benchmark results (`tests/algorithm_benchmark*.py`) are obtained on synthetic
instances in abstract cost units. The Docker demo (`demo/`) reports real
measurements in seconds, separately from the synthetic results.

## License

MIT - see [LICENSE](LICENSE).
