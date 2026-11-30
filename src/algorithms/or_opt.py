"""Or-opt local search: relocate short segments without reversing them.

Move: take a segment of ``L`` consecutive tests (``1 <= L <= 3`` by default)
starting at route position ``i`` and re-insert it, in the same order, after
the node at position ``k`` of the route. START (position 0) never moves, but a
segment may be inserted directly after it (``k = 0``).

With ``p = r[i-1]`` (node before the segment), ``s0``/``sL`` (first/last node
of the segment), ``q = r[i+L]`` (node after it, if any), ``a = r[k]`` and
``b = r[k+1]`` (if any)::

    removal   = C[p, q] - C[p, s0] - C[sL, q]      (C[p, q] and C[sL, q] only if q exists)
    insertion = C[a, s0] + C[sL, b] - C[a, b]      (C[sL, b] and C[a, b] only if b exists)
    delta     = removal + insertion

The edges inside the segment keep their direction, so their costs do not
change. This makes Or-opt naturally suited to asymmetric matrices: only three
edges are removed and three added (fewer at the end of the open path).

Strategy: best improvement over all segment lengths, start positions and
insertion points; ties go to the lowest ``(i, L, k)``. One pass checks about
``max_segment_length * n^2`` moves; for each ``(i, L)`` all ``k`` are
evaluated at once with NumPy.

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

DEFAULT_MAX_SEGMENT_LENGTH = 3
"""Classic Or-opt relocates segments of 1, 2 or 3 nodes."""


def or_opt(
    cost_matrix: np.ndarray,
    initial_route: Optional[Sequence[int]] = None,
    max_iterations: Optional[int] = None,
    max_segment_length: int = DEFAULT_MAX_SEGMENT_LENGTH,
) -> RouteResult:
    """Improve a route by relocating short segments (no reversal).

    Args:
        cost_matrix: Square, possibly asymmetric, transition cost matrix with
            START at index 0.
        initial_route: Route to improve; ``None`` uses Nearest Neighbour. The
            given sequence is not modified.
        max_iterations: Maximum number of applied moves; ``None`` means run
            until no improving move exists (an Or-opt local optimum).
        max_segment_length: Longest segment that may be moved.

    Returns:
        The improved route and its cost. The cost is never higher than the
        cost of ``initial_route``.

    Raises:
        ValueError: If the matrix or initial route is invalid,
            ``max_iterations`` is negative, or ``max_segment_length < 1``.
    """
    validate_cost_matrix(cost_matrix)
    matrix = np.asarray(cost_matrix, dtype=float)
    num_nodes = matrix.shape[0]

    if max_iterations is not None and max_iterations < 0:
        raise ValueError(f"max_iterations must be non-negative, got {max_iterations}")
    if max_segment_length < 1:
        raise ValueError(f"max_segment_length must be at least 1, got {max_segment_length}")
    if initial_route is None:
        initial_route = nearest_neighbour(matrix).route
    validate_route(initial_route, num_nodes)

    route = [int(node) for node in initial_route]
    iterations = 0

    while max_iterations is None or iterations < max_iterations:
        move = _best_move(np.array(route, dtype=np.intp), matrix, max_segment_length)
        if move is None:
            break
        route = _apply_move(route, *move)
        iterations += 1

    return make_route_result(route, cost_matrix)


def _best_move(
    route: np.ndarray, matrix: np.ndarray, max_segment_length: int
) -> Optional[tuple[int, int, int]]:
    """Return the best improving move ``(i, length, k)``, or ``None``."""
    last = len(route) - 1
    best_delta = -IMPROVEMENT_TOLERANCE
    best_move: Optional[tuple[int, int, int]] = None

    for i in range(1, last + 1):
        for length in range(1, max_segment_length + 1):
            if i + length - 1 > last:
                break
            positions, deltas = _relocation_deltas(route, matrix, i, length)
            if len(deltas) == 0:
                continue
            best = int(np.argmin(deltas))  # first minimum = lowest k
            if deltas[best] < best_delta:  # strict: keeps the lowest (i, L) on ties
                best_delta = float(deltas[best])
                best_move = (i, length, int(positions[best]))

    return best_move


def _relocation_deltas(
    route: np.ndarray, matrix: np.ndarray, i: int, length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return insertion positions ``k`` and the cost change for each.

    The segment is ``route[i : i + length]``. Positions ``k`` in
    ``i-1 .. i+length-1`` are excluded: ``k = i-1`` is the segment's current
    place, the others lie inside the segment.
    """
    last = len(route) - 1
    end = i + length - 1
    previous, first, final = route[i - 1], route[i], route[end]
    has_next = end < last

    # Cost change of cutting the segment out and closing the gap p -> q.
    removal = -matrix[previous, first]
    if has_next:
        following = route[end + 1]
        removal += matrix[previous, following] - matrix[final, following]

    positions = np.concatenate([np.arange(0, i - 1), np.arange(end + 1, last + 1)])
    if len(positions) == 0:
        return positions, np.empty(0)

    # Insert between a = r[k] and b = r[k+1]; when k is the last position there is no b.
    before = route[positions]
    insertion = matrix[before, first]
    has_after = positions < last
    after = route[positions[has_after] + 1]
    insertion[has_after] += matrix[final, after] - matrix[before[has_after], after]

    return positions, removal + insertion


def _apply_move(route: list[int], i: int, length: int, k: int) -> list[int]:
    """Return a new route with ``route[i : i+length]`` moved after ``route[k]``."""
    segment = route[i : i + length]
    remaining = route[:i] + route[i + length :]
    insert_at = k + 1 if k < i else k + 1 - length
    return remaining[:insert_at] + segment + remaining[insert_at:]


def _relocation_delta(
    route: Sequence[int], matrix: np.ndarray, i: int, length: int, k: int
) -> float:
    """Reference (unvectorized) cost change of moving a segment after ``route[k]``.

    Written directly from the formula in the module docstring; used by the
    tests as an independent check of :func:`_relocation_deltas`.
    """
    last = len(route) - 1
    end = i + length - 1
    previous, first, final = route[i - 1], route[i], route[end]

    delta = -matrix[previous, first]
    if end < last:
        following = route[end + 1]
        delta += matrix[previous, following] - matrix[final, following]

    delta += matrix[route[k], first]
    if k < last:
        delta += matrix[final, route[k + 1]] - matrix[route[k], route[k + 1]]
    return float(delta)
