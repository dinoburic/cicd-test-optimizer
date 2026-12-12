"""Tests for route construction and optimization algorithms."""

import itertools
import random
from functools import partial

import numpy as np
import pytest

from src.algorithms.baseline import original_order, random_order
from src.algorithms.held_karp import held_karp
from src.algorithms.nearest_neighbour import nearest_neighbour
from src.algorithms.or_opt import (
    _apply_move,
    _relocation_delta,
    _relocation_deltas,
    or_opt,
)
from src.algorithms.two_opt import (
    _edge_costs,
    _reversal_delta,
    _reversal_deltas_from,
    two_opt,
)
from src.algorithms.simulated_annealing import (
    _SEGMENT,
    _SWAP,
    _MoveProposer,
    _segment_delta,
    _swap_delta,
    simulated_annealing,
)
from src.algorithms.simulated_annealing import _apply_move as _apply_sa_move
from src.generator.instance_generator import TestGenerator
from src.generator.services import EXTENDED_SERVICES, EXTENDED_TEST_PROFILES
from src.models.grouping import build_grouped_cost_matrix, expand_route
from src.utils.route_utils import RouteResult, is_valid_route, route_cost

# Every algorithm that must satisfy the shared contract.
ALGORITHMS = {
    "original_order": original_order,
    "random_order": partial(random_order, seed=0),
    "nearest_neighbour": nearest_neighbour,
    "two_opt": two_opt,
    "or_opt": or_opt,
    "simulated_annealing": partial(simulated_annealing, seed=0),
}

# Hand-made asymmetric matrix: index 0 is START.
MATRIX = np.array(
    [
        [0, 5, 2, 9],
        [99, 0, 4, 1],
        [99, 8, 0, 6],
        [99, 3, 7, 0],
    ],
    dtype=float,
)


def _generated_matrix(n: int, seed: int, extended: bool = False) -> np.ndarray:
    if extended:
        generator = TestGenerator(
            seed=seed, services=EXTENDED_SERVICES, test_profiles=EXTENDED_TEST_PROFILES
        )
    else:
        generator = TestGenerator(seed=seed)
    matrix, _ = generator.build_cost_matrix(generator.generate_test_suite(n))
    return matrix


# --- Shared contract ---------------------------------------------------------


@pytest.mark.parametrize("algorithm", ALGORITHMS.values(), ids=ALGORITHMS.keys())
@pytest.mark.parametrize("n, seed", [(10, 1), (50, 2), (100, 3)])
def test_contract_on_generated_instances(algorithm, n, seed):
    matrix = _generated_matrix(n, seed)
    result = algorithm(matrix)
    assert isinstance(result, RouteResult)
    assert is_valid_route(result.route, n + 1)
    assert result.cost == route_cost(result.route, matrix)


@pytest.mark.parametrize("algorithm", ALGORITHMS.values(), ids=ALGORITHMS.keys())
def test_start_only_matrix(algorithm):
    assert algorithm(np.zeros((1, 1))) == RouteResult(route=[0], cost=0.0)


@pytest.mark.parametrize("algorithm", ALGORITHMS.values(), ids=ALGORITHMS.keys())
def test_single_test(algorithm):
    matrix = np.array([[0, 7], [3, 0]], dtype=float)
    assert algorithm(matrix) == RouteResult(route=[0, 1], cost=7.0)


@pytest.mark.parametrize("algorithm", ALGORITHMS.values(), ids=ALGORITHMS.keys())
def test_rejects_non_square_matrix(algorithm):
    with pytest.raises(ValueError):
        algorithm(np.zeros((2, 3)))


@pytest.mark.parametrize("algorithm", ALGORITHMS.values(), ids=ALGORITHMS.keys())
def test_does_not_modify_matrix(algorithm):
    matrix = _generated_matrix(20, 4)
    copy = matrix.copy()
    algorithm(matrix)
    np.testing.assert_array_equal(matrix, copy)


# --- Original order ----------------------------------------------------------


def test_original_order_is_identity():
    assert original_order(MATRIX) == RouteResult(route=[0, 1, 2, 3], cost=5 + 4 + 6)


# --- Random order ------------------------------------------------------------


def test_random_order_is_reproducible_with_seed():
    matrix = _generated_matrix(50, 5)
    assert random_order(matrix, seed=7) == random_order(matrix, seed=7)


def test_random_order_differs_between_seeds():
    matrix = _generated_matrix(50, 5)
    assert random_order(matrix, seed=1).route != random_order(matrix, seed=2).route


def test_random_order_covers_all_permutations():
    routes = {tuple(random_order(MATRIX, seed=seed).route) for seed in range(200)}
    assert len(routes) == 6  # 3! orders of the three tests, START always first


# --- Nearest Neighbour -------------------------------------------------------


def test_nearest_neighbour_on_hand_made_matrix():
    # START -> 2 (cost 2) -> 3 (cost 6, cheaper than 8 to node 1) -> 1 (cost 3)
    assert nearest_neighbour(MATRIX) == RouteResult(route=[0, 2, 3, 1], cost=2 + 6 + 3)


def test_nearest_neighbour_uses_outgoing_direction():
    # From node 1: outgoing 1->2 costs 10, 1->3 costs 1, so NN must go to 3.
    # The incoming costs are the opposite (2->1 = 1, 3->1 = 10), so using
    # the wrong direction would pick node 2 instead.
    matrix = np.array(
        [
            [0, 1, 5, 5],
            [99, 0, 10, 1],
            [99, 1, 0, 10],
            [99, 10, 1, 0],
        ],
        dtype=float,
    )
    assert nearest_neighbour(matrix) == RouteResult(route=[0, 1, 3, 2], cost=1 + 1 + 1)


def test_nearest_neighbour_breaks_ties_by_lowest_index():
    matrix = np.zeros((5, 5))
    assert nearest_neighbour(matrix).route == [0, 1, 2, 3, 4]


def test_nearest_neighbour_is_deterministic():
    matrix = _generated_matrix(100, 6)
    assert nearest_neighbour(matrix) == nearest_neighbour(matrix)


def test_nearest_neighbour_groups_identical_configurations():
    # With the triangle-inequality cost model, NN visits all tests that share
    # the current configuration (0-cost moves) before switching away.
    generator = TestGenerator(seed=8)
    tests = generator.generate_test_suite(60)
    matrix, nodes = generator.build_cost_matrix(tests)
    route = nearest_neighbour(matrix).route
    configurations = [frozenset(nodes[index]["components"]) for index in route[1:]]
    blocks = [c for k, c in enumerate(configurations) if k == 0 or c != configurations[k - 1]]
    assert len(blocks) == len(set(configurations))


# --- 2-opt -------------------------------------------------------------------


def _random_asymmetric_matrix(num_nodes: int, seed: int) -> np.ndarray:
    matrix = np.random.default_rng(seed).integers(0, 50, size=(num_nodes, num_nodes))
    np.fill_diagonal(matrix, 0)
    return matrix.astype(float)


def _reverse(route, i, j):
    return route[:i] + route[i : j + 1][::-1] + route[j + 1 :]


def _brute_force_optimum(matrix: np.ndarray) -> float:
    tests = range(1, matrix.shape[0])
    return min(route_cost([0, *order], matrix) for order in itertools.permutations(tests))


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("num_nodes", [3, 4, 8, 15])
def test_two_opt_deltas_match_actual_cost_change(num_nodes, seed):
    matrix = _random_asymmetric_matrix(num_nodes, seed)
    route = [0, *np.random.default_rng(seed + 100).permutation(range(1, num_nodes)).tolist()]
    forward, backward = _edge_costs(np.array(route), matrix)
    before = route_cost(route, matrix)
    last = num_nodes - 1

    for i in range(1, last):
        fast = _reversal_deltas_from(np.array(route), matrix, forward, backward, i)
        assert len(fast) == last - i
        for j in range(i + 1, last + 1):
            actual = route_cost(_reverse(route, i, j), matrix) - before
            assert _reversal_delta(route, matrix, i, j) == pytest.approx(actual)
            assert fast[j - i - 1] == pytest.approx(actual)


def test_two_opt_does_not_use_symmetric_shortcut():
    # Reversing [1, 2] looks like a gain of 18 from the 4 boundary edges, but
    # the inner edge 1 -> 2 (cost 1) becomes 2 -> 1 (cost 100): a loss of 81.
    matrix = np.array(
        [
            [0, 10, 1, 50],
            [99, 0, 1, 1],
            [99, 100, 0, 10],
            [99, 99, 50, 0],
        ],
        dtype=float,
    )
    route = [0, 1, 2, 3]
    boundary_only = (matrix[0, 2] - matrix[0, 1]) + (matrix[1, 3] - matrix[2, 3])
    assert boundary_only == -18
    assert _reversal_delta(route, matrix, 1, 2) == 81
    assert two_opt(matrix, initial_route=route) == RouteResult(route=route, cost=21.0)


def test_two_opt_reverses_tail_of_open_path():
    # Best route needs the last two tests swapped; j = n has no right edge.
    matrix = np.array(
        [
            [0, 1, 9, 9],
            [9, 0, 9, 1],
            [9, 9, 0, 9],
            [9, 9, 1, 0],
        ],
        dtype=float,
    )
    assert two_opt(matrix, initial_route=[0, 1, 2, 3]) == RouteResult([0, 1, 3, 2], 3.0)


@pytest.mark.parametrize("extended", [False, True], ids=["default", "extended"])
@pytest.mark.parametrize("n, seed", [(20, 1), (60, 2), (120, 3)])
def test_two_opt_never_worse_than_initial_route(n, seed, extended):
    matrix = _generated_matrix(n, seed, extended)
    for start in (original_order(matrix), random_order(matrix, seed=seed), nearest_neighbour(matrix)):
        assert two_opt(matrix, initial_route=start.route).cost <= start.cost


@pytest.mark.parametrize("seed", range(5))
def test_two_opt_result_is_local_optimum(seed):
    matrix = _random_asymmetric_matrix(12, seed)
    result = two_opt(matrix, initial_route=list(range(12)))
    last = len(result.route) - 1
    for i in range(1, last):
        for j in range(i + 1, last + 1):
            assert route_cost(_reverse(result.route, i, j), matrix) >= result.cost - 1e-9


@pytest.mark.parametrize("seed", range(5))
def test_two_opt_not_below_brute_force_optimum(seed):
    matrix = _random_asymmetric_matrix(7, seed)
    optimum = _brute_force_optimum(matrix)
    for start in (list(range(7)), nearest_neighbour(matrix).route):
        assert two_opt(matrix, initial_route=start).cost >= optimum - 1e-9


def test_two_opt_defaults_to_nearest_neighbour_start():
    matrix = _generated_matrix(50, 7, extended=True)
    assert two_opt(matrix) == two_opt(matrix, initial_route=nearest_neighbour(matrix).route)
    assert two_opt(matrix).cost <= nearest_neighbour(matrix).cost


def test_two_opt_is_deterministic_and_keeps_input_route():
    matrix = _generated_matrix(60, 8, extended=True)
    initial = list(range(61))
    first = two_opt(matrix, initial_route=initial)
    assert initial == list(range(61))
    assert two_opt(matrix, initial_route=initial) == first


def test_two_opt_max_iterations():
    matrix = _generated_matrix(40, 9, extended=True)
    initial = original_order(matrix)
    assert two_opt(matrix, initial_route=initial.route, max_iterations=0) == initial
    one_move = two_opt(matrix, initial_route=initial.route, max_iterations=1)
    assert one_move.cost < initial.cost
    with pytest.raises(ValueError):
        two_opt(matrix, max_iterations=-1)


@pytest.mark.parametrize("route", [[0, 1, 1, 3], [1, 0, 2, 3], [0, 1, 2]])
def test_two_opt_rejects_invalid_initial_route(route):
    with pytest.raises(ValueError):
        two_opt(MATRIX, initial_route=route)


# --- Or-opt ------------------------------------------------------------------


def _all_or_opt_moves(num_nodes: int, max_segment_length: int = 3):
    last = num_nodes - 1
    for i in range(1, last + 1):
        for length in range(1, max_segment_length + 1):
            end = i + length - 1
            if end > last:
                break
            for k in range(0, last + 1):
                if not i - 1 <= k <= end:
                    yield i, length, k


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("num_nodes", [2, 3, 4, 5, 9, 15])
def test_or_opt_deltas_match_actual_cost_change(num_nodes, seed):
    matrix = _random_asymmetric_matrix(num_nodes, seed)
    route = [0, *np.random.default_rng(seed + 100).permutation(range(1, num_nodes)).tolist()]
    before = route_cost(route, matrix)

    fast = {}
    last = num_nodes - 1
    for i in range(1, last + 1):
        for length in range(1, 4):
            if i + length - 1 > last:
                break
            positions, deltas = _relocation_deltas(np.array(route), matrix, i, length)
            fast.update({(i, length, int(k)): d for k, d in zip(positions, deltas)})

    moves = list(_all_or_opt_moves(num_nodes))
    assert set(fast) == set(moves)
    for i, length, k in moves:
        moved = _apply_move(route, i, length, k)
        actual = route_cost(moved, matrix) - before
        assert _relocation_delta(route, matrix, i, length, k) == pytest.approx(actual)
        assert fast[(i, length, k)] == pytest.approx(actual)


def test_or_opt_moves_keep_segment_order_and_start():
    route = [0, 1, 2, 3, 4, 5, 6]
    assert _apply_move(route, 2, 3, 6) == [0, 1, 5, 6, 2, 3, 4]  # to the end
    assert _apply_move(route, 4, 2, 0) == [0, 4, 5, 1, 2, 3, 6]  # right after START
    assert _apply_move(route, 1, 1, 2) == [0, 2, 1, 3, 4, 5, 6]  # past its neighbour
    for i, length, k in _all_or_opt_moves(7):
        moved = _apply_move(route, i, length, k)
        assert moved[0] == 0 and sorted(moved) == route and moved != route
        start = moved.index(route[i])
        assert moved[start : start + length] == route[i : i + length]


def test_or_opt_finds_move_that_two_opt_cannot():
    # Optimal route [0, 3, 1, 2] moves block [1, 2] after 3 without reversing
    # it; every 2-opt reversal from [0, 1, 2, 3] is worse.
    matrix = np.full((4, 4), 50.0)
    np.fill_diagonal(matrix, 0)
    matrix[0, 1], matrix[1, 2], matrix[2, 3] = 10, 1, 10
    matrix[0, 3], matrix[3, 1] = 1, 1
    start = [0, 1, 2, 3]
    assert two_opt(matrix, initial_route=start) == RouteResult(start, 21.0)
    assert or_opt(matrix, initial_route=start) == RouteResult([0, 3, 1, 2], 3.0)
    assert _brute_force_optimum(matrix) == 3.0


@pytest.mark.parametrize("extended", [False, True], ids=["default", "extended"])
@pytest.mark.parametrize("n, seed", [(20, 1), (60, 2), (120, 3)])
def test_or_opt_never_worse_than_initial_route(n, seed, extended):
    matrix = _generated_matrix(n, seed, extended)
    starts = (original_order(matrix), random_order(matrix, seed=seed),
              nearest_neighbour(matrix), two_opt(matrix))
    for start in starts:
        assert or_opt(matrix, initial_route=start.route).cost <= start.cost


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("max_segment_length", [1, 2, 3])
def test_or_opt_result_is_local_optimum(seed, max_segment_length):
    matrix = _random_asymmetric_matrix(11, seed)
    result = or_opt(matrix, initial_route=list(range(11)),
                    max_segment_length=max_segment_length)
    for i, length, k in _all_or_opt_moves(11, max_segment_length):
        moved = _apply_move(result.route, i, length, k)
        assert route_cost(moved, matrix) >= result.cost - 1e-9


@pytest.mark.parametrize("seed", range(5))
def test_or_opt_not_below_brute_force_optimum(seed):
    matrix = _random_asymmetric_matrix(7, seed)
    optimum = _brute_force_optimum(matrix)
    for start in (list(range(7)), nearest_neighbour(matrix).route):
        assert or_opt(matrix, initial_route=start).cost >= optimum - 1e-9


def test_or_opt_defaults_to_nearest_neighbour_start():
    matrix = _generated_matrix(50, 7, extended=True)
    assert or_opt(matrix) == or_opt(matrix, initial_route=nearest_neighbour(matrix).route)


def test_or_opt_is_deterministic_and_keeps_input_route():
    matrix = _generated_matrix(60, 8, extended=True)
    initial = list(range(61))
    first = or_opt(matrix, initial_route=initial)
    assert initial == list(range(61))
    assert or_opt(matrix, initial_route=initial) == first


def test_or_opt_max_iterations():
    matrix = _generated_matrix(40, 9, extended=True)
    initial = original_order(matrix)
    assert or_opt(matrix, initial_route=initial.route, max_iterations=0) == initial
    assert or_opt(matrix, initial_route=initial.route, max_iterations=1).cost < initial.cost
    with pytest.raises(ValueError):
        or_opt(matrix, max_iterations=-1)


def test_or_opt_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        or_opt(MATRIX, max_segment_length=0)
    for route in ([0, 1, 1, 3], [1, 0, 2, 3], [0, 1, 2]):
        with pytest.raises(ValueError):
            or_opt(MATRIX, initial_route=route)


# --- Held-Karp ---------------------------------------------------------------


def test_held_karp_start_only_and_single_test():
    assert held_karp(np.zeros((1, 1))) == RouteResult(route=[0], cost=0.0)
    assert held_karp(np.array([[0, 7], [3, 0]], dtype=float)) == RouteResult([0, 1], 7.0)


def test_held_karp_rejects_non_square_matrix():
    with pytest.raises(ValueError):
        held_karp(np.zeros((2, 3)))


def test_held_karp_on_hand_made_matrix():
    # Optimal open path 0 -> 2 -> 3 -> 1 costs 2 + 6 + 3 = 11.
    assert held_karp(MATRIX) == RouteResult(route=[0, 2, 3, 1], cost=11.0)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("num_nodes", [3, 4, 6, 8])
def test_held_karp_matches_brute_force(num_nodes, seed):
    matrix = _random_asymmetric_matrix(num_nodes, seed)
    result = held_karp(matrix)
    assert is_valid_route(result.route, num_nodes)
    assert result.cost == _brute_force_optimum(matrix)


def test_held_karp_ignores_return_to_start():
    # A closed-tour solver would pick 0 -> 1 -> 2 -> 0 (cost 1 + 1 + 1 = 3)
    # over 0 -> 2 -> 1 (cost 2 + 2 = 4 as a path, 2 + 2 + 100 as a tour).
    # As an open path, 0 -> 1 -> 2 costs 2 and is optimal.
    matrix = np.array([[0, 1, 2], [1, 0, 1], [100, 2, 0]], dtype=float)
    assert held_karp(matrix) == RouteResult(route=[0, 1, 2], cost=2.0)
    matrix[1:, 0] = 1000  # transitions into START never matter
    assert held_karp(matrix).cost == 2.0


@pytest.mark.parametrize("seed", range(3))
def test_held_karp_lower_bound_for_heuristics(seed):
    matrix = _generated_matrix(12, seed, extended=True)
    optimum = held_karp(matrix).cost
    for algorithm in ALGORITHMS.values():
        assert algorithm(matrix).cost >= optimum - 1e-9


def test_held_karp_grouped_matches_ungrouped():
    generator = TestGenerator(seed=7, services=EXTENDED_SERVICES, test_profiles=EXTENDED_TEST_PROFILES)
    tests = generator.generate_test_suite(14)
    full, _ = generator.build_cost_matrix(tests)
    grouped, nodes = build_grouped_cost_matrix(tests, EXTENDED_SERVICES)
    grouped_result = held_karp(grouped)
    route = expand_route(grouped_result.route, nodes)
    assert route_cost(route, full) == grouped_result.cost == held_karp(full).cost


def test_held_karp_does_not_modify_matrix():
    matrix = _generated_matrix(10, 4)
    copy = matrix.copy()
    held_karp(matrix)
    np.testing.assert_array_equal(matrix, copy)


def test_held_karp_refuses_too_many_tests():
    with pytest.raises(ValueError, match="limited"):
        held_karp(np.zeros((6, 6)), max_tests=4)


# --- Simulated Annealing -----------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("num_nodes", [3, 4, 8, 15])
def test_simulated_annealing_deltas_match_actual_cost_change(num_nodes, seed):
    matrix = _random_asymmetric_matrix(num_nodes, seed)
    costs = matrix.tolist()
    route = [0, *np.random.default_rng(seed + 100).permutation(range(1, num_nodes)).tolist()]
    before = route_cost(route, matrix)

    for i, j in itertools.permutations(range(1, num_nodes), 2):
        moved = list(route)
        _apply_sa_move(moved, (_SWAP, i, j, 0))
        assert _swap_delta(route, costs, i, j) == pytest.approx(route_cost(moved, matrix) - before)

    for i, length, k in _all_or_opt_moves(num_nodes, max_segment_length=num_nodes - 2):
        moved = list(route)
        _apply_sa_move(moved, (_SEGMENT, i, length, k))
        assert moved == _apply_move(route, i, length, k)
        assert _segment_delta(route, costs, i, length, k) == pytest.approx(
            route_cost(moved, matrix) - before
        )
    assert route_cost(route, matrix) == before  # delta helpers leave the route unchanged


@pytest.mark.parametrize("num_tests, max_length", [(2, 1), (5, 1), (5, 4), (12, 3)])
def test_simulated_annealing_proposes_only_valid_moves(num_tests, max_length):
    propose = _MoveProposer(num_tests, max_length, random.Random(0))
    route = list(range(num_tests + 1))
    seen_segments = set()
    for _ in range(20_000):
        move = propose()
        moved = list(route)
        _apply_sa_move(moved, move)
        assert moved[0] == 0 and sorted(moved) == route and moved != route
        if move[0] == _SEGMENT:
            seen_segments.add(move[1:])
    # Every Or-opt move is reachable.
    assert seen_segments == set(_all_or_opt_moves(num_tests + 1, max_length))


@pytest.mark.parametrize("n, seed, extended", [(20, 1, False), (50, 2, True), (100, 3, True)])
def test_simulated_annealing_never_worse_than_initial_route(n, seed, extended):
    matrix = _generated_matrix(n, seed, extended)
    for initial in (original_order(matrix), nearest_neighbour(matrix)):
        assert simulated_annealing(matrix, initial.route, seed=seed).cost <= initial.cost


@pytest.mark.parametrize("seed", range(5))
def test_simulated_annealing_finds_optimum_on_small_instances(seed):
    matrix = _random_asymmetric_matrix(8, seed)
    result = simulated_annealing(matrix, seed=seed, max_iterations=20_000)
    assert result.cost == _brute_force_optimum(matrix)


def test_simulated_annealing_improves_original_order():
    matrix = _generated_matrix(100, 5, extended=True)
    assert simulated_annealing(matrix, original_order(matrix).route, seed=0).cost < (
        original_order(matrix).cost
    )


def test_simulated_annealing_is_reproducible_and_keeps_input_route():
    matrix = _generated_matrix(40, 6, extended=True)
    initial = original_order(matrix).route
    snapshot = list(initial)
    first = simulated_annealing(matrix, initial, seed=42)
    assert simulated_annealing(matrix, initial, seed=42) == first
    assert initial == snapshot


def test_simulated_annealing_zero_iterations_returns_initial_route():
    matrix = _generated_matrix(10, 1)
    initial = original_order(matrix)
    assert simulated_annealing(matrix, initial.route, seed=0, max_iterations=0) == initial


def test_simulated_annealing_handles_all_zero_matrix():
    assert simulated_annealing(np.zeros((5, 5)), seed=0).cost == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iterations": -1},
        {"initial_temperature": 0},
        {"final_temperature_ratio": 0},
        {"final_temperature_ratio": 1.5},
        {"initial_route": [1, 0, 2]},
    ],
)
def test_simulated_annealing_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        simulated_annealing(np.zeros((3, 3)), **kwargs)
