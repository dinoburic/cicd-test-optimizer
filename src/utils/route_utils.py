"""Route cost and validation helpers shared by algorithms, tests and experiments.

Route format used throughout the project:

- a route is a sequence of cost-matrix indices;
- it starts with the START node, ``START_INDEX == 0``;
- it visits every node ``0..n`` of an ``(n+1) x (n+1)`` matrix exactly once;
- it is an open path: no edge back to START is added to its cost.

Example for 3 tests: ``[0, 2, 1, 3]`` costs
``C[0, 2] + C[2, 1] + C[1, 3]``.

Every algorithm returns a :class:`RouteResult` (route plus its cost), built
with :func:`make_route_result` so the route is validated and the cost is
always computed the same way.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

START_INDEX = 0
"""Matrix index of the START node (empty execution environment)."""


class RouteResult(NamedTuple):
    """Result returned by every algorithm.

    Attributes:
        route: Matrix indices in visiting order, starting at ``START_INDEX``.
        cost: Total switching cost of ``route`` (open path, no return to START).

    Being a named tuple, it can be unpacked: ``route, cost = algorithm(matrix)``.
    """

    route: list[int]
    cost: float


def validate_cost_matrix(cost_matrix: np.ndarray) -> None:
    """Check that ``cost_matrix`` is a non-empty, square 2-D array.

    Asymmetry is allowed and expected.

    Raises:
        ValueError: If the matrix is not square, 2-D and non-empty.
    """
    matrix = np.asarray(cost_matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"cost matrix must be square and 2-D, got shape {matrix.shape}")
    if matrix.shape[0] == 0:
        raise ValueError("cost matrix must contain at least the START node")


def validate_route(route: Sequence[int], num_nodes: int) -> None:
    """Check that ``route`` is a valid open path over ``num_nodes`` nodes.

    Args:
        route: Matrix indices in visiting order.
        num_nodes: Number of nodes including START (the matrix dimension).

    Raises:
        ValueError: If the route does not start at START, contains a
            non-integer or out-of-range index, repeats a node, or misses a node.
    """
    if num_nodes < 1:
        raise ValueError(f"num_nodes must be at least 1 (START), got {num_nodes}")
    if len(route) == 0:
        raise ValueError("route is empty; it must start with the START node")

    for position, node in enumerate(route):
        if isinstance(node, (bool, np.bool_)) or not isinstance(node, (int, np.integer)):
            raise ValueError(f"route[{position}] = {node!r} is not an integer index")
        if not 0 <= node < num_nodes:
            raise ValueError(f"route[{position}] = {node} is outside 0..{num_nodes - 1}")

    if route[0] != START_INDEX:
        raise ValueError(f"route must start at START ({START_INDEX}), got {route[0]}")

    seen: set[int] = set()
    duplicates: set[int] = set()
    for node in route:
        if node in seen:
            duplicates.add(int(node))
        seen.add(int(node))
    if duplicates:
        raise ValueError(f"route visits nodes more than once: {sorted(duplicates)}")

    missing = sorted(set(range(num_nodes)) - seen)
    if missing:
        raise ValueError(f"route does not visit nodes: {missing}")


def is_valid_route(route: Sequence[int], num_nodes: int) -> bool:
    """Return ``True`` if ``route`` passes :func:`validate_route`."""
    try:
        validate_route(route, num_nodes)
    except ValueError:
        return False
    return True


def route_cost(route: Sequence[int], cost_matrix: np.ndarray, validate: bool = True) -> float:
    """Return the total switching cost of an open path (no return to START).

    Args:
        route: Matrix indices in visiting order, starting at START.
        cost_matrix: Square, possibly asymmetric, transition cost matrix.
        validate: Validate the matrix and route first. Algorithms that only
            produce valid routes may pass ``False`` in hot loops.

    Returns:
        ``sum(cost_matrix[route[k], route[k + 1]])`` over consecutive pairs;
        ``0.0`` for a route consisting of START only.

    Raises:
        ValueError: If ``validate`` is true and the matrix or route is invalid.
    """
    matrix = np.asarray(cost_matrix)
    if validate:
        validate_cost_matrix(matrix)
        validate_route(route, matrix.shape[0])

    indices = np.asarray(route, dtype=np.intp)
    return float(matrix[indices[:-1], indices[1:]].sum())


def make_route_result(route: Sequence[int], cost_matrix: np.ndarray) -> RouteResult:
    """Validate ``route`` and return it together with its cost.

    Algorithms should build their return value with this function rather than
    reporting a cost tracked internally, so that every reported cost is
    recomputed from the matrix in the same way.

    Args:
        route: Matrix indices in visiting order, starting at START.
        cost_matrix: Square, possibly asymmetric, transition cost matrix.

    Returns:
        A :class:`RouteResult` whose ``route`` is a new list of Python ints.

    Raises:
        ValueError: If the matrix or route is invalid.
    """
    cost = route_cost(route, cost_matrix, validate=True)
    return RouteResult(route=[int(node) for node in route], cost=cost)
