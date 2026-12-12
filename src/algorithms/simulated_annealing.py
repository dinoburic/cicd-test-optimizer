"""Simulated Annealing for the open-path ATSP with a fixed START node.

The search walks through routes ``[0, r1, ..., rn]``; START (position 0) never
moves and the cost is that of the open path (no return to START), exactly as
in :func:`src.utils.route_utils.route_cost`.

Moves (chosen with equal probability; START is never touched):

- **swap**: exchange the tests at two positions ``i != j`` in ``1..n``;
- **segment relocation**: take ``L`` consecutive tests starting at position
  ``i`` and re-insert them, in the same order, after the node at position
  ``k`` (an Or-opt move). ``L`` is drawn uniformly from
  ``1..max_segment_length``; long segments let the search move a whole block
  of tests with the same configuration at once, which single-test moves
  cannot do without first paying to break the block apart.

Neither move reverses part of the route, so with an asymmetric matrix only the
edges at the changed positions differ and every delta is computed in O(1)
from at most eight matrix entries (a swap of two non-adjacent tests changes
four edges, a segment relocation three). Applying an accepted relocation and
copying a new best route take O(n) list operations, so a run is O(I * n) in
the worst case for I iterations.

Acceptance (Metropolis): an improving or equal move is always accepted; a
worse move with ``delta > 0`` is accepted with probability ``exp(-delta / T)``.

Cooling: geometric, ``T_k = T0 * alpha^k`` with ``alpha`` chosen so that the
temperature falls from ``T0`` to ``T0 * final_temperature_ratio`` over
``max_iterations`` iterations. When ``initial_temperature`` is not given, ``T0``
is calibrated from the instance: a worsening move of average size is accepted
with probability 1/2 at the start. This keeps the schedule independent of the
cost unit (abstract units or measured seconds).

The best route seen during the search is returned, so the result is never
worse than the initial route (Nearest Neighbour by default).

All randomness comes from ``random.Random(seed)``: the same seed gives the
same result.

Use on large suites: run it on the grouped matrix
(``src.models.grouping.build_grouped_cost_matrix``) and expand the route
afterwards. On the ungrouped matrix an improving move usually has to carry a
whole block of identical tests to one specific place, and random proposals
almost never hit it: with a few hundred tests SA then stays at its starting
route, while on the grouped matrix (tens of nodes) it beats 2-opt.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Optional

import numpy as np

from src.algorithms.nearest_neighbour import nearest_neighbour
from src.utils.route_utils import (
    RouteResult,
    make_route_result,
    route_cost,
    validate_cost_matrix,
    validate_route,
)

DEFAULT_ITERATIONS_PER_TEST = 1000
"""Default iteration budget per test (``max_iterations = 1000 * n``) ..."""

MIN_DEFAULT_ITERATIONS = 100_000
"""... but never fewer than this many iterations by default."""

DEFAULT_FINAL_TEMPERATURE_RATIO = 1e-3
"""Final temperature as a fraction of the initial temperature."""

DEFAULT_SEGMENT_FRACTION = 0.1
"""Default ``max_segment_length``: this fraction of the tests (at least 3)."""

_CALIBRATION_SAMPLES = 200
"""Random moves sampled to calibrate the initial temperature."""


def simulated_annealing(
    cost_matrix: np.ndarray,
    initial_route: Optional[Sequence[int]] = None,
    seed: Optional[int] = None,
    max_iterations: Optional[int] = None,
    initial_temperature: Optional[float] = None,
    final_temperature_ratio: float = DEFAULT_FINAL_TEMPERATURE_RATIO,
    max_segment_length: Optional[int] = None,
) -> RouteResult:
    """Improve a route with simulated annealing (swap and segment moves).

    Args:
        cost_matrix: Square, possibly asymmetric, transition cost matrix with
            START at index 0.
        initial_route: Route to start from; ``None`` uses Nearest Neighbour.
            The given sequence is not modified.
        seed: Random seed; ``None`` gives non-deterministic output.
        max_iterations: Number of proposed moves; ``None`` means
            ``max(MIN_DEFAULT_ITERATIONS, DEFAULT_ITERATIONS_PER_TEST * n)``.
        initial_temperature: Starting temperature ``T0 > 0``; ``None``
            calibrates it from the instance (see the module docstring).
        final_temperature_ratio: ``T_final / T0``, in ``(0, 1]``.
        max_segment_length: Longest segment moved by one segment relocation;
            ``None`` means ``max(3, DEFAULT_SEGMENT_FRACTION * n)``. Capped
            at ``n - 1``.

    Returns:
        The best route found and its cost, never higher than the cost of
        ``initial_route``.

    Raises:
        ValueError: If the matrix or initial route is invalid, or a parameter
            is out of range.
    """
    validate_cost_matrix(cost_matrix)
    matrix = np.asarray(cost_matrix, dtype=float)
    num_nodes = matrix.shape[0]
    num_tests = num_nodes - 1

    if max_iterations is not None and max_iterations < 0:
        raise ValueError(f"max_iterations must be non-negative, got {max_iterations}")
    if initial_temperature is not None and initial_temperature <= 0:
        raise ValueError(f"initial_temperature must be positive, got {initial_temperature}")
    if not 0 < final_temperature_ratio <= 1:
        raise ValueError(
            f"final_temperature_ratio must be in (0, 1], got {final_temperature_ratio}"
        )
    if max_segment_length is not None and max_segment_length < 1:
        raise ValueError(f"max_segment_length must be at least 1, got {max_segment_length}")
    if initial_route is None:
        initial_route = nearest_neighbour(matrix).route
    validate_route(initial_route, num_nodes)
    if max_iterations is None:
        max_iterations = max(MIN_DEFAULT_ITERATIONS, DEFAULT_ITERATIONS_PER_TEST * num_tests)
    if max_segment_length is None:
        max_segment_length = max(3, int(DEFAULT_SEGMENT_FRACTION * num_tests))

    route = [int(node) for node in initial_route]
    if num_tests < 2 or max_iterations == 0:
        return make_route_result(route, cost_matrix)

    rng = random.Random(seed)
    costs = matrix.tolist()  # plain lists: much faster element access than NumPy

    max_segment_length = min(max_segment_length, num_tests - 1)
    propose = _MoveProposer(num_tests, max_segment_length, rng)

    if initial_temperature is None:
        initial_temperature = _calibrate_temperature(route, costs, propose)
    temperature = initial_temperature
    alpha = final_temperature_ratio ** (1 / max_iterations)

    current_cost = route_cost(route, matrix, validate=False)
    best_cost = current_cost
    best_route = list(route)

    for _ in range(max_iterations):
        move = propose()
        delta = _move_delta(route, costs, move)

        if delta <= 0 or rng.random() < math.exp(-delta / temperature):
            _apply_move(route, move)
            current_cost += delta
            if current_cost < best_cost - 1e-9:
                best_cost = current_cost
                best_route = list(route)

        temperature *= alpha

    return make_route_result(best_route, cost_matrix)


_SWAP = 0
_SEGMENT = 1

Move = tuple[int, int, int, int]
"""``(_SWAP, i, j, 0)`` or ``(_SEGMENT, i, length, k)`` in route positions."""


class _MoveProposer:
    """Draws random swap and segment-relocation moves (START excluded)."""

    def __init__(self, num_tests: int, max_segment_length: int, rng: random.Random):
        self.num_tests = num_tests
        self.max_segment_length = max_segment_length
        self.rng = rng

    def __call__(self) -> Move:
        rng, num_tests = self.rng, self.num_tests
        if rng.random() < 0.5:
            i = rng.randint(1, num_tests)
            j = rng.randint(1, num_tests - 1)
            if j >= i:
                j += 1
            return (_SWAP, i, j, 0)

        length = rng.randint(1, self.max_segment_length)
        i = rng.randint(1, num_tests - length + 1)
        # Insertion points k leaving the route unchanged are i-1 .. i+length-1;
        # the num_tests - length others are 0 .. i-2 and i+length .. num_tests.
        choice = rng.randrange(num_tests - length)
        k = choice if choice <= i - 2 else choice + length + 1
        return (_SEGMENT, i, length, k)


def _move_delta(route: list[int], costs: list[list[float]], move: Move) -> float:
    kind, a, b, c = move
    if kind == _SWAP:
        return _swap_delta(route, costs, a, b)
    return _segment_delta(route, costs, a, b, c)


def _apply_move(route: list[int], move: Move) -> None:
    """Apply ``move`` to ``route`` in place."""
    kind, i, b, k = move
    if kind == _SWAP:
        route[i], route[b] = route[b], route[i]
        return
    length = b
    segment = route[i : i + length]
    del route[i : i + length]
    insert_at = k + 1 if k < i else k + 1 - length
    route[insert_at:insert_at] = segment


def _swap_delta(route: list[int], costs: list[list[float]], i: int, j: int) -> float:
    """Cost change of exchanging the tests at positions ``i`` and ``j``."""
    last = len(route) - 1
    # Edge p is route[p] -> route[p + 1]; only edges touching i or j change.
    edges = {p for p in (i - 1, i, j - 1, j) if 0 <= p < last}
    before = sum(costs[route[p]][route[p + 1]] for p in edges)
    route[i], route[j] = route[j], route[i]
    after = sum(costs[route[p]][route[p + 1]] for p in edges)
    route[i], route[j] = route[j], route[i]
    return after - before


def _segment_delta(
    route: list[int], costs: list[list[float]], i: int, length: int, k: int
) -> float:
    """Cost change of moving ``route[i : i + length]`` after ``route[k]``.

    The segment ``first .. final`` is cut out of ``before -> first ... final ->
    after`` (leaving ``before -> after``) and put between ``route[k]`` and
    ``route[k + 1]``. Edges inside the segment keep their direction and cost.
    Missing neighbours at the end of the open path are skipped.
    """
    last = len(route) - 1
    end = i + length - 1
    before, first, final = route[i - 1], route[i], route[end]
    left = route[k]

    delta = costs[left][first] - costs[before][first]
    if end < last:
        after = route[end + 1]
        delta += costs[before][after] - costs[final][after]
    if k < last:
        right = route[k + 1]
        delta += costs[final][right] - costs[left][right]
    return delta


def _calibrate_temperature(
    route: list[int], costs: list[list[float]], propose: _MoveProposer
) -> float:
    """Temperature at which an average worsening move is accepted with p = 1/2."""
    worsening = []
    for _ in range(_CALIBRATION_SAMPLES):
        delta = _move_delta(route, costs, propose())
        if delta > 0:
            worsening.append(delta)
    if not worsening:
        return 1.0
    return (sum(worsening) / len(worsening)) / math.log(2)
