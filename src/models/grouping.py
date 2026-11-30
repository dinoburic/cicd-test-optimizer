"""Grouping of tests with identical environment configurations.

Tests that need exactly the same services cost 0 to switch between, so in a
good route they always run back to back. Grouping turns each distinct
configuration into a single node, which:

- shrinks the problem from ``n`` tests to at most the number of distinct
  configurations (e.g. 500 tests -> at most 41 nodes with the extended
  catalogue), so Held-Karp becomes feasible for large suites;
- lets local search move whole groups at once (Or-opt would otherwise have to
  move up to dozens of identical tests one segment of 3 at a time).

Grouping never loses optimality: by the triangle inequality, removing a test
from the route and re-inserting it next to an identical test never increases
the cost, so some optimal route keeps every group together.

Typical use::

    matrix, nodes = build_grouped_cost_matrix(tests, services)
    grouped = two_opt(matrix)
    route = expand_route(grouped.route, nodes)       # indices of the full matrix
    result = make_route_result(route, full_matrix)   # same cost as grouped.cost

Baselines that are defined on individual tests (original order, random order)
should be evaluated on the full, ungrouped matrix.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Union

import numpy as np

from src.generator.services import DEFAULT_SERVICES, ServiceCost
from src.models.cost_matrix import build_cost_matrix
from src.models.test_case import TestCase
from src.utils.route_utils import START_INDEX, validate_route


class TestGroup(TestCase):
    """Tests sharing one configuration; usable wherever a ``TestCase`` is.

    Attributes:
        id: Group number (0-based, in order of first appearance).
        type: Distinct test categories in the group, comma-separated.
        components: The shared service configuration.
        test_ids: ``id`` of each member test, in original order.
        member_indices: Matrix index of each member in the *ungrouped* cost
            matrix (``position in tests + 1``), in original order.
    """

    test_ids: list[Union[int, str]]
    member_indices: list[int]


TestGroup.__test__ = False  # type: ignore[attr-defined]  # not a pytest test class


def group_tests(tests: Sequence[TestCase]) -> list[TestGroup]:
    """Group tests by identical service configuration.

    Groups are ordered by the first appearance of their configuration in
    ``tests``; members keep their original order.
    """
    groups: dict[frozenset[str], TestGroup] = {}
    for position, test in enumerate(tests):
        key = frozenset(test["components"])
        if key not in groups:
            groups[key] = {
                "id": len(groups),
                "type": test["type"],
                "components": set(key),
                "test_ids": [],
                "member_indices": [],
            }
        group = groups[key]
        if test["type"] not in group["type"].split(", "):
            group["type"] += f", {test['type']}"
        group["test_ids"].append(test["id"])
        group["member_indices"].append(position + 1)
    return list(groups.values())


def build_grouped_cost_matrix(
    tests: Sequence[TestCase],
    services: Mapping[str, ServiceCost] = DEFAULT_SERVICES,
) -> tuple[np.ndarray, list[TestCase]]:
    """Build the cost matrix over groups of identical configurations.

    Returns:
        ``(matrix, nodes)`` in the same layout as
        :func:`src.models.cost_matrix.build_cost_matrix`: ``nodes[0]`` is
        START and ``nodes[g + 1]`` is the :class:`TestGroup` with ``id == g``.
    """
    return build_cost_matrix(group_tests(tests), services)


def expand_route(grouped_route: Sequence[int], grouped_nodes: Sequence[TestCase]) -> list[int]:
    """Turn a route over groups into a route over the full, ungrouped matrix.

    Each group is replaced by its member tests in original order. The expanded
    route has the same cost on the full matrix as ``grouped_route`` has on the
    grouped matrix, because consecutive members of a group cost 0.

    Args:
        grouped_route: Valid route over the grouped matrix.
        grouped_nodes: ``nodes`` returned by :func:`build_grouped_cost_matrix`.

    Raises:
        ValueError: If ``grouped_route`` is not a valid route over the groups.
    """
    validate_route(grouped_route, len(grouped_nodes))
    route = [START_INDEX]
    for node in grouped_route[1:]:
        route.extend(grouped_nodes[node]["member_indices"])  # type: ignore[typeddict-item]
    return route
