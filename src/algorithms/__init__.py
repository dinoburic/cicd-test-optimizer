"""Route construction and optimization algorithms.

Shared contract for every algorithm in this package:

- Input: the cost matrix only (never generator internals), plus
  algorithm-specific parameters such as an initial route or a random ``seed``.
- Output: a ``RouteResult(route, cost)`` from ``src.utils.route_utils``,
  created with ``make_route_result(route, cost_matrix)``.
- The route starts at the START node (index 0), visits every test exactly
  once, and has no return-to-START cost.
- Asymmetric matrices must be handled correctly.
- Execution time is measured by the benchmarking code in ``experiments/``,
  not inside the algorithms.
"""
