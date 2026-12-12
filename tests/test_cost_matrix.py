"""Tests for transition cost and cost matrix construction."""

import numpy as np

from src.generator.instance_generator import generate_test_suite
from src.generator.services import DEFAULT_SERVICES
from src.models.cost_matrix import build_cost_matrix, calculate_transition_cost
from src.models.test_case import START_NODE_ID


def _setup(*names):
    return sum(DEFAULT_SERVICES[name]["setup"] for name in names)


def _teardown(*names):
    return sum(DEFAULT_SERVICES[name]["teardown"] for name in names)


def test_identical_configurations_cost_nothing():
    assert calculate_transition_cost({"PostgreSQL", "Redis"}, {"Redis", "PostgreSQL"}) == 0


def test_shared_services_are_kept():
    cost = calculate_transition_cost({"PostgreSQL", "Redis"}, {"Kafka", "Redis"})
    assert cost == _teardown("PostgreSQL") + _setup("Kafka")


def test_cost_is_asymmetric():
    forward = calculate_transition_cost({"PostgreSQL"}, {"Kafka"})
    backward = calculate_transition_cost({"Kafka"}, {"PostgreSQL"})
    assert forward == _teardown("PostgreSQL") + _setup("Kafka")
    assert backward == _teardown("Kafka") + _setup("PostgreSQL")
    assert forward != backward


def test_custom_service_costs():
    services = {"A": {"setup": 7, "teardown": 2}, "B": {"setup": 1, "teardown": 4}}
    assert calculate_transition_cost({"A"}, {"B"}, services) == 2 + 1


def test_matrix_shape_start_node_and_diagonal():
    tests = generate_test_suite(15, seed=11)
    matrix, nodes = build_cost_matrix(tests)

    assert matrix.shape == (16, 16)
    assert nodes[0]["id"] == START_NODE_ID and nodes[0]["components"] == set()
    assert nodes[1:] == tests
    np.testing.assert_array_equal(np.diag(matrix), 0)


def test_start_row_is_total_setup_cost():
    tests = generate_test_suite(15, seed=11)
    matrix, _ = build_cost_matrix(tests)
    for index, test in enumerate(tests, start=1):
        assert matrix[0, index] == _setup(*test["components"])


def test_matrix_entries_match_transition_cost():
    tests = generate_test_suite(12, seed=4)
    matrix, nodes = build_cost_matrix(tests)
    for i, node_from in enumerate(nodes):
        for j, node_to in enumerate(nodes):
            if i != j:
                expected = calculate_transition_cost(node_from["components"], node_to["components"])
                assert matrix[i, j] == expected


def test_triangle_inequality_holds():
    matrix, _ = build_cost_matrix(generate_test_suite(25, seed=8))
    # c(i, k) <= c(i, j) + c(j, k) for all i, j, k
    assert np.all(matrix[:, None, :] <= matrix[:, :, None] + matrix[None, :, :])


def test_cost_splits_into_symmetric_part_and_potential():
    # c(i, j) = (d(i, j) + phi(S_j) - phi(S_i)) / 2, with the symmetric
    # d(i, j) = sum of (setup + teardown) over S_i ^ S_j and
    # phi(S) = sum of (setup - teardown) over S.
    matrix, nodes = build_cost_matrix(generate_test_suite(25, seed=3))
    weight = {s: c["setup"] + c["teardown"] for s, c in DEFAULT_SERVICES.items()}
    phi = [sum(DEFAULT_SERVICES[s]["setup"] - DEFAULT_SERVICES[s]["teardown"] for s in node["components"])
           for node in nodes]
    for i, node_from in enumerate(nodes):
        for j, node_to in enumerate(nodes):
            d = sum(weight[s] for s in set(node_from["components"]) ^ set(node_to["components"]))
            assert matrix[i, j] == (d + phi[j] - phi[i]) / 2


def test_empty_suite_gives_start_only_matrix():
    matrix, nodes = build_cost_matrix([])
    assert matrix.shape == (1, 1)
    assert len(nodes) == 1
