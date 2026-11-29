"""Transition costs and the asymmetric cost matrix.

The transition cost from configuration A to configuration B is the sum of the
teardown costs of services in A but not in B, plus the setup costs of services
in B but not in A. Shared services cost nothing.

Matrix layout (identical to ``NASP_test_generator.ipynb``):

- index 0 is the START node (empty environment);
- index ``k + 1`` is ``tests[k]``;
- the diagonal is 0;
- column 0 (transitions into START) is filled in but never used by a valid
  open-path route.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from src.generator.services import DEFAULT_SERVICES, ServiceCost
from src.models.test_case import TestCase, create_start_node


def calculate_transition_cost(
    components_from: Iterable[str],
    components_to: Iterable[str],
    services: Mapping[str, ServiceCost] = DEFAULT_SERVICES,
) -> float:
    """Return the cost of switching from one service configuration to another.

    Args:
        components_from: Services active before the switch.
        components_to: Services required after the switch.
        services: Setup/teardown costs per service name.

    Raises:
        KeyError: If a component is missing from ``services``.
    """
    current = set(components_from)
    target = set(components_to)
    teardown_cost = sum(services[name]["teardown"] for name in current - target)
    setup_cost = sum(services[name]["setup"] for name in target - current)
    return teardown_cost + setup_cost


def build_cost_matrix(
    tests: Sequence[TestCase],
    services: Mapping[str, ServiceCost] = DEFAULT_SERVICES,
) -> tuple[np.ndarray, list[TestCase]]:
    """Build the (n+1) x (n+1) asymmetric cost matrix with a START node.

    Args:
        tests: Generated tests, each with a ``components`` set.
        services: Setup/teardown costs per service name.

    Returns:
        ``(matrix, all_nodes)`` where ``all_nodes[0]`` is the START node and
        ``all_nodes[k + 1]`` is ``tests[k]``. ``matrix[i, j]`` is the cost of
        switching from ``all_nodes[i]`` to ``all_nodes[j]`` (dtype float64).
    """
    all_nodes = [create_start_node(), *tests]
    size = len(all_nodes)
    matrix = np.zeros((size, size))

    for i in range(size):
        for j in range(size):
            if i != j:
                matrix[i, j] = calculate_transition_cost(
                    all_nodes[i]["components"], all_nodes[j]["components"], services
                )

    return matrix, all_nodes
