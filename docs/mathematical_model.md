# Mathematical Model

## Formulation

The problem is modeled as an **asymmetric Traveling Salesman Problem (ATSP)**
in its **open Hamiltonian path** variant with a **fixed starting node**.

- Node `0` is **START**: an empty execution environment.
- Nodes `1..n` are tests (or groups of tests with identical configurations).
- Each node `i` has a configuration `S_i`, a set of required services
  (`S_0 = {}`).
- A route is a permutation `pi = (0, pi_1, ..., pi_n)` of all nodes starting
  at `0`, visiting every test exactly once.
- The route does **not** return to START.

## Transition Cost

For a service `s` with setup cost `setup(s)` and teardown cost `teardown(s)`:

```
c(i, j) = sum_{s in S_i \ S_j} teardown(s)  +  sum_{s in S_j \ S_i} setup(s)
```

Services present in both configurations incur no cost. `c(i, i) = 0`.

Since `setup(s) != teardown(s)` in general, `c(i, j) != c(j, i)`: the cost
matrix `C` is **asymmetric**.

## Objective

```
minimize  Cost(pi) = sum_{k=0}^{n-1} c(pi_k, pi_{k+1})
```

No return edge `c(pi_n, 0)` is included. Consequently, column `0` of the
matrix (transitions *into* START) is never used by a valid route.

## Properties Relevant to Algorithm Design

- **Asymmetry:** reversing a route segment changes its cost. Symmetric-TSP
  shortcuts (e.g. the four-edge 2-opt delta) are not valid; reversed segments
  must be re-evaluated.
- **Zero-cost edges:** tests with identical configurations have `c(i, j) = 0`
  in both directions, so many optimal solutions may exist. Grouping identical
  configurations into one node reduces instance size without changing the
  optimal cost. This is implemented in `src/models/grouping.py`
  (`build_grouped_cost_matrix`, `expand_route`).
- **Triangle inequality:** with this cost definition,
  `c(i, k) <= c(i, j) + c(j, k)` holds, since each service changed between `i`
  and `k` must also be changed somewhere along `i -> j -> k`.
- **Exact solution:** Held-Karp runs in `O(n^2 * 2^n)` time and `O(n * 2^n)`
  memory, practical only for small `n` (roughly up to 20 nodes, or more after
  grouping identical configurations).

## Reference Implementation

The current prototype is `notebooks/NASP_test_generator.ipynb` (`TestGenerator`):
START has index `0` in the matrix; generated test with `id = i` has matrix
index `i + 1`.
