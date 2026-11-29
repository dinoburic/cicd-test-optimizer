"""Nearest Neighbour constructive heuristic starting from the START node.

Starting at START, repeatedly move to the unvisited test with the cheapest
transition from the current test, until every test has been visited.

Asymmetry: the choice uses the cost of the outgoing edge
``cost_matrix[current, candidate]`` (row of the current node), never the
reverse direction.

Ties: when several candidates have the same minimum cost, the one with the
lowest matrix index is chosen, so results are deterministic. Ties are common
here because tests with identical configurations are 0 apart.

Complexity: O(n^2) time, O(n) extra memory.
"""

from __future__ import annotations

import numpy as np

from src.utils.route_utils import (
    START_INDEX,
    RouteResult,
    make_route_result,
    validate_cost_matrix,
)


def nearest_neighbour(cost_matrix: np.ndarray) -> RouteResult:
    """Build a route greedily by always taking the cheapest next transition.

    Args:
        cost_matrix: Square, possibly asymmetric, transition cost matrix with
            START at index 0.

    Returns:
        The Nearest Neighbour route and its cost.
    """
    validate_cost_matrix(cost_matrix)
    matrix = np.asarray(cost_matrix, dtype=float)
    num_nodes = matrix.shape[0]

    visited = np.zeros(num_nodes, dtype=bool)
    visited[START_INDEX] = True
    route = [START_INDEX]
    current = START_INDEX

    for _ in range(num_nodes - 1):
        candidate_costs = np.where(visited, np.inf, matrix[current])
        next_node = int(np.argmin(candidate_costs))  # first minimum = lowest index
        route.append(next_node)
        visited[next_node] = True
        current = next_node

    return make_route_result(route, cost_matrix)
