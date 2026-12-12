"""Held-Karp dynamic programming: the exact optimal open path from START.

Exponential in time and memory, so it is intended only for small instances
(or grouped matrices with few distinct configurations), to provide optimal
reference values for the optimality gap.

Model: the route starts at START (index 0), visits every test exactly once and
does **not** return to START. Column 0 of the matrix (transitions into START)
is therefore never used. This is what distinguishes it from the textbook
Held-Karp, which solves the closed tour and adds ``C[k, 0]`` at the end.

State, for tests ``1..n`` (test ``t`` is bit ``t - 1`` of ``mask``)::

    D[mask, k] = cheapest path that starts at START, visits exactly the tests
                 in ``mask`` and ends at test ``k`` (``k`` in ``mask``)

    D[{k}, k]         = C[0, k]
    D[mask | {k}, k]  = min_{m in mask} D[mask, m] + C[m, k]     (k not in mask)
    optimum           = min_k D[all, k]                          (no return edge)

Masks are processed layer by layer (by number of tests in the mask), so every
subset is finished before its supersets. The minimisation over ``m`` is
vectorised with NumPy for a whole block of masks of one layer at once.

Ties: the lowest-index predecessor and the lowest-index final test win, so the
result is deterministic.

Complexity: O(n^2 * 2^n) time, O(n * 2^n) memory.
"""

from __future__ import annotations

import numpy as np

from src.utils.route_utils import (
    START_INDEX,
    RouteResult,
    make_route_result,
    validate_cost_matrix,
)

DEFAULT_MAX_TESTS = 20
"""Largest number of tests (nodes excluding START) accepted by default.

At 20 tests the DP table needs about 170 MB (float64) plus 20 MB for the
predecessors; every extra test doubles that.
"""

_BLOCK_SIZE = 4096
"""Masks processed per vectorised step (bounds the temporary array size)."""


def held_karp(cost_matrix: np.ndarray, max_tests: int = DEFAULT_MAX_TESTS) -> RouteResult:
    """Return an optimal open path from START over all tests.

    Args:
        cost_matrix: Square, possibly asymmetric, transition cost matrix with
            START at index 0.
        max_tests: Refuse instances with more tests than this, to avoid
            exhausting memory. Group identical configurations first
            (``src.models.grouping``) to shrink large suites.

    Returns:
        An optimal route and its cost.

    Raises:
        ValueError: If the matrix is invalid or has more than ``max_tests``
            tests.
    """
    validate_cost_matrix(cost_matrix)
    matrix = np.asarray(cost_matrix, dtype=float)
    num_tests = matrix.shape[0] - 1

    if num_tests > max_tests:
        raise ValueError(
            f"Held-Karp is limited to {max_tests} tests, got {num_tests}; "
            "group identical configurations or raise max_tests"
        )
    if num_tests == 0:
        return make_route_result([START_INDEX], cost_matrix)

    # Costs between tests only: tests[m, k] = C[m + 1, k + 1].
    tests = matrix[1:, 1:]
    num_masks = 1 << num_tests
    full_mask = num_masks - 1
    bits = 1 << np.arange(num_tests)

    best = np.full((num_masks, num_tests), np.inf)
    parent = np.full((num_masks, num_tests), -1, dtype=np.int8)
    best[bits, np.arange(num_tests)] = matrix[START_INDEX, 1:]

    # Layer by subset size: every mask of size s is final once all masks of
    # size s - 1 have been extended, so layers are processed in order and each
    # layer in blocks of at most _BLOCK_SIZE masks.
    all_masks = np.arange(num_masks)
    sizes = np.zeros(num_masks, dtype=np.int8)
    for bit in bits:
        sizes += (all_masks & bit) != 0
    for size in range(1, num_tests):
        layer = all_masks[sizes == size]
        for block_start in range(0, len(layer), _BLOCK_SIZE):
            _extend(layer[block_start : block_start + _BLOCK_SIZE], best, parent, tests, bits)

    last = int(np.argmin(best[full_mask]))  # first minimum = lowest index
    reversed_tests = []
    mask = full_mask
    while last != -1:
        reversed_tests.append(last + 1)  # back to matrix index
        previous = int(parent[mask, last])
        mask &= ~(1 << last)
        last = previous

    return make_route_result([START_INDEX, *reversed(reversed_tests)], cost_matrix)


def _extend(
    masks: np.ndarray,
    best: np.ndarray,
    parent: np.ndarray,
    tests: np.ndarray,
    bits: np.ndarray,
) -> None:
    """Extend every finished state of ``masks`` by one test not yet visited."""
    # candidates[b, m, k] = D[mask_b, m] + C[m, k]
    candidates = best[masks][:, :, None] + tests[None, :, :]
    predecessors = np.argmin(candidates, axis=1)  # first minimum = lowest m
    costs = np.take_along_axis(candidates, predecessors[:, None, :], axis=1)[:, 0, :]

    for k in range(len(bits)):
        outside = (masks & bits[k]) == 0
        targets = masks[outside] | bits[k]
        # Each (target, k) has exactly one source mask: target without k.
        best[targets, k] = costs[outside, k]
        parent[targets, k] = predecessors[outside, k]

