"""Tests for route cost and validation helpers."""

import numpy as np
import pytest

from src.generator.instance_generator import TestGenerator
from src.utils.route_utils import (
    START_INDEX,
    RouteResult,
    is_valid_route,
    make_route_result,
    route_cost,
    validate_cost_matrix,
    validate_route,
)

# Small hand-made asymmetric matrix: index 0 is START.
MATRIX = np.array(
    [
        [0, 10, 20, 30],
        [99, 0, 1, 7],
        [99, 4, 0, 2],
        [99, 5, 3, 0],
    ],
    dtype=float,
)


def test_route_cost_open_path_without_return():
    assert route_cost([0, 1, 2, 3], MATRIX) == 10 + 1 + 2


def test_route_cost_respects_asymmetry():
    assert route_cost([0, 1, 2, 3], MATRIX) != route_cost([0, 3, 2, 1], MATRIX)
    assert route_cost([0, 3, 2, 1], MATRIX) == 30 + 3 + 4


def test_column_zero_is_never_used():
    # Values in column 0 (into START) must not affect any valid route's cost.
    altered = MATRIX.copy()
    altered[1:, 0] = 1e9
    assert route_cost([0, 2, 3, 1], altered) == route_cost([0, 2, 3, 1], MATRIX)


def test_route_cost_start_only():
    assert route_cost([0], np.zeros((1, 1))) == 0.0


def test_route_cost_returns_python_float_and_accepts_numpy_routes():
    cost = route_cost(np.array([0, 2, 1, 3]), MATRIX)
    assert isinstance(cost, float)
    assert cost == 20 + 4 + 7


def test_route_cost_matches_manual_sum_on_generated_instance():
    generator = TestGenerator(seed=42)
    matrix, nodes = generator.build_cost_matrix(generator.generate_test_suite(20))
    route = list(range(len(nodes)))
    expected = sum(matrix[route[k], route[k + 1]] for k in range(len(route) - 1))
    assert route_cost(route, matrix) == pytest.approx(expected)


def test_route_cost_without_validation():
    assert route_cost([0, 1, 2, 3], MATRIX, validate=False) == 13


@pytest.mark.parametrize(
    "route, message",
    [
        ([], "empty"),
        ([1, 0, 2, 3], "start at START"),
        ([0, 1, 1, 3], "more than once"),
        ([0, 1, 2], "does not visit"),
        ([0, 1, 2, 3, 3], "more than once"),
        ([0, 1, 2, 4], "outside"),
        ([0, -1, 2, 3], "outside"),
        ([0, 1.0, 2, 3], "not an integer"),
        ([0, True, 2, 3], "not an integer"),
    ],
)
def test_invalid_routes_are_rejected(route, message):
    with pytest.raises(ValueError, match=message):
        validate_route(route, 4)
    assert not is_valid_route(route, 4)
    with pytest.raises(ValueError):
        route_cost(route, MATRIX)


def test_valid_routes_are_accepted():
    for route in ([0, 1, 2, 3], [0, 3, 1, 2], (0, 2, 3, 1), np.array([0, 3, 2, 1])):
        validate_route(route, 4)
        assert is_valid_route(route, 4)
    assert START_INDEX == 0


@pytest.mark.parametrize("matrix", [np.zeros((2, 3)), np.zeros(4), np.zeros((0, 0))])
def test_invalid_matrices_are_rejected(matrix):
    with pytest.raises(ValueError):
        validate_cost_matrix(matrix)


def test_invalid_node_count():
    with pytest.raises(ValueError):
        validate_route([0], 0)


def test_make_route_result_returns_route_and_cost():
    result = make_route_result([0, 3, 2, 1], MATRIX)
    assert isinstance(result, RouteResult)
    assert result.route == [0, 3, 2, 1]
    assert result.cost == route_cost([0, 3, 2, 1], MATRIX)


def test_make_route_result_can_be_unpacked():
    route, cost = make_route_result([0, 1, 2, 3], MATRIX)
    assert route == [0, 1, 2, 3]
    assert cost == 13.0


def test_make_route_result_normalises_route_to_python_ints():
    original = np.array([0, 2, 1, 3])
    result = make_route_result(original, MATRIX)
    assert all(type(node) is int for node in result.route)
    original[1] = 3  # later changes to the input must not affect the result
    assert result.route == [0, 2, 1, 3]


def test_make_route_result_rejects_invalid_route():
    with pytest.raises(ValueError):
        make_route_result([0, 1, 1, 3], MATRIX)
