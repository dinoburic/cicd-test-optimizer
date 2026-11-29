"""2-opt local search adapted for asymmetric cost matrices and open paths.

Move: for a route ``r = [0, r1, ..., rn]`` with START fixed at position 0, the
move ``(i, j)`` with ``1 <= i < j <= n`` reverses the segment ``r[i..j]``.
Because the path is open, ``j = n`` is allowed (the segment runs to the end
and has no right-hand neighbour).

Why the symmetric formula is wrong here: in symmetric TSP only the two edges
at the segment ends change, so a move is evaluated from 4 edges. Reversing a
segment also flips the direction of every edge *inside* it, and with an
asymmetric matrix ``C[a, b] != C[b, a]``, so those edges change cost too::

    boundary = C[r[i-1], r[j]] - C[r[i-1], r[i]]
             + C[r[i], r[j+1]] - C[r[j], r[j+1]]      (only if j < n)
    inner    = sum_{k=i}^{j-1} (C[r[k+1], r[k]] - C[r[k], r[k+1]])
    delta    = boundary + inner

For a fixed ``i`` the inner term grows by one edge per step of ``j``, so every
move is evaluated in O(1) and a full scan of all moves takes O(n^2). The scan
for a fixed ``i`` is vectorized with NumPy (a cumulative sum over ``j``).

Strategy: best improvement. Each pass applies the single best improving move
(ties go to the lowest ``(i, j)``), until no move improves the route.

Default starting route: Nearest Neighbour.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import numpy as np

from src.algorithms.nearest_neighbour import nearest_neighbour
from src.utils.route_utils import (
    RouteResult,
    make_route_result,
    validate_cost_matrix,
    validate_route,
)

IMPROVEMENT_TOLERANCE = 1e-9
"""A move counts as improving only if it lowers the cost by more than this."""


def two_opt(
    cost_matrix: np.ndarray,
    initial_route: Optional[Sequence[int]] = None,
    max_iterations: Optional[int] = None,
) -> RouteResult:
    """Improve a route with asymmetric-aware 2-opt (segment reversal) moves.

    Args:
        cost_matrix: Square, possibly asymmetric, transition cost matrix with
            START at index 0.
        initial_route: Route to improve; ``None`` uses Nearest Neighbour. The
            given sequence is not modified.
        max_iterations: Maximum number of applied moves; ``None`` means run
            until no improving move exists (a 2-opt local optimum).

    Returns:
        The improved route and its cost. The cost is never higher than the
        cost of ``initial_route``.

    Raises:
        ValueError: If the matrix or initial route is invalid, or
            ``max_iterations`` is negative.
    """
    validate_cost_matrix(cost_matrix)
    matrix = np.asarray(cost_matrix, dtype=float)
    num_nodes = matrix.shape[0]

    if max_iterations is not None and max_iterations < 0:
        raise ValueError(f"max_iterations must be non-negative, got {max_iterations}")
    if initial_route is None:
        initial_route = nearest_neighbour(matrix).route
    validate_route(initial_route, num_nodes)

    route = np.array(initial_route, dtype=np.intp)
    last = num_nodes - 1
    iterations = 0

    while max_iterations is None or iterations < max_iterations:
        forward, backward = _edge_costs(route, matrix)
        best_delta = -IMPROVEMENT_TOLERANCE
        best_move: Optional[tuple[int, int]] = None

        for i in range(1, last):  # need j > i, so i <= last - 1
            deltas = _reversal_deltas_from(route, matrix, forward, backward, i)
            position = int(np.argmin(deltas))  # first minimum = lowest j
            if deltas[position] < best_delta:  # strict: keeps the lowest i on ties
                best_delta = float(deltas[position])
                best_move = (i, i + 1 + position)

        if best_move is None:
            break
        i, j = best_move
        route[i : j + 1] = route[i : j + 1][::-1]
        iterations += 1

    return make_route_result(route, cost_matrix)


def _edge_costs(route: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the cost of each route edge forwards and backwards.

    ``forward[k] = C[r[k], r[k+1]]`` and ``backward[k] = C[r[k+1], r[k]]``.
    """
    return matrix[route[:-1], route[1:]], matrix[route[1:], route[:-1]]


def _reversal_deltas_from(
    route: np.ndarray,
    matrix: np.ndarray,
    forward: np.ndarray,
    backward: np.ndarray,
    i: int,
) -> np.ndarray:
    """Return the cost change of reversing ``route[i..j]`` for every ``j > i``.

    Element ``m`` of the result belongs to ``j = i + 1 + m``.
    """
    last = len(route) - 1
    end_nodes = route[i + 1 :]  # r[j] for j = i+1 .. last

    # Inner edges flip direction: running sum of (backward - forward) over k = i .. j-1.
    inner = np.cumsum(backward[i:] - forward[i:])

    # Left boundary: r[i-1] -> r[i] becomes r[i-1] -> r[j].
    left = matrix[route[i - 1], end_nodes] - forward[i - 1]

    # Right boundary (only when j < last): r[j] -> r[j+1] becomes r[i] -> r[j+1].
    right = np.zeros(last - i)
    right[:-1] = matrix[route[i], route[i + 2 :]] - forward[i + 1 :]

    return left + right + inner


def _reversal_delta(route: Sequence[int], matrix: np.ndarray, i: int, j: int) -> float:
    """Reference (unvectorized) cost change of reversing ``route[i..j]``.

    Written directly from the formula in the module docstring; used by the
    tests as an independent check of :func:`_reversal_deltas_from`.
    """
    last = len(route) - 1
    delta = matrix[route[i - 1], route[j]] - matrix[route[i - 1], route[i]]
    if j < last:
        delta += matrix[route[i], route[j + 1]] - matrix[route[j], route[j + 1]]
    for k in range(i, j):
        delta += matrix[route[k + 1], route[k]] - matrix[route[k], route[k + 1]]
    return float(delta)
