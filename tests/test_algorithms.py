"""Tests for route construction and optimization algorithms."""

from functools import partial

import numpy as np
import pytest

from src.algorithms.baseline import original_order, random_order
from src.algorithms.nearest_neighbour import nearest_neighbour
from src.generator.instance_generator import TestGenerator
from src.utils.route_utils import RouteResult, is_valid_route, route_cost

# Every algorithm that must satisfy the shared contract.
ALGORITHMS = {
    "original_order": original_order,
    "random_order": partial(random_order, seed=0),
    "nearest_neighbour": nearest_neighbour,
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


def _generated_matrix(n: int, seed: int) -> np.ndarray:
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
