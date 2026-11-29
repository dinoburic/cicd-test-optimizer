"""Baseline execution orders: original (generation) order and random order.

These are reference points, not optimizers. The original order is the
starting point for RQ1 ("how much can switching costs be reduced?").
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np

from src.utils.route_utils import (
    START_INDEX,
    RouteResult,
    make_route_result,
    validate_cost_matrix,
)


def original_order(cost_matrix: np.ndarray) -> RouteResult:
    """Run the tests in the order they were generated.

    The route is ``[0, 1, 2, ..., n]``: START followed by the tests in matrix
    order, which matches the generator's test ids (test ``id = k`` is matrix
    index ``k + 1``).

    Args:
        cost_matrix: Square, possibly asymmetric, transition cost matrix with
            START at index 0.

    Returns:
        The original-order route and its cost.
    """
    validate_cost_matrix(cost_matrix)
    num_nodes = np.asarray(cost_matrix).shape[0]
    return make_route_result(list(range(num_nodes)), cost_matrix)


def random_order(cost_matrix: np.ndarray, seed: Optional[int] = None) -> RouteResult:
    """Run the tests in a uniformly random order after START.

    Args:
        cost_matrix: Square, possibly asymmetric, transition cost matrix with
            START at index 0.
        seed: Random seed; ``None`` gives a non-deterministic order.

    Returns:
        A random route starting at START and its cost.
    """
    validate_cost_matrix(cost_matrix)
    num_nodes = np.asarray(cost_matrix).shape[0]
    tests = [node for node in range(num_nodes) if node != START_INDEX]
    random.Random(seed).shuffle(tests)
    return make_route_result([START_INDEX, *tests], cost_matrix)
