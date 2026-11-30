"""Tests for grouping tests with identical configurations."""

import itertools
from itertools import groupby

import numpy as np
import pytest

from src.algorithms.baseline import original_order, random_order
from src.algorithms.nearest_neighbour import nearest_neighbour
from src.algorithms.or_opt import or_opt
from src.algorithms.two_opt import two_opt
from src.generator.instance_generator import TestGenerator, count_distinct_configurations
from src.generator.services import EXTENDED_SERVICES, EXTENDED_TEST_PROFILES
from src.models.cost_matrix import build_cost_matrix
from src.models.grouping import build_grouped_cost_matrix, expand_route, group_tests
from src.utils.route_utils import is_valid_route, make_route_result, route_cost


def _instance(n, seed, extended=True):
    if extended:
        generator = TestGenerator(
            seed=seed, services=EXTENDED_SERVICES, test_profiles=EXTENDED_TEST_PROFILES
        )
    else:
        generator = TestGenerator(seed=seed)
    tests = generator.generate_test_suite(n)
    return tests, generator.components


def _brute_force_optimum(matrix):
    tests = range(1, matrix.shape[0])
    return min(route_cost([0, *order], matrix) for order in itertools.permutations(tests))


def test_groups_partition_tests_by_configuration():
    tests, _ = _instance(200, 1)
    groups = group_tests(tests)

    assert len(groups) == count_distinct_configurations(tests)
    assert [g["id"] for g in groups] == list(range(len(groups)))
    all_members = sorted(index for g in groups for index in g["member_indices"])
    assert all_members == list(range(1, len(tests) + 1))
    for group in groups:
        assert group["member_indices"] == sorted(group["member_indices"])
        for index, test_id in zip(group["member_indices"], group["test_ids"]):
            test = tests[index - 1]
            assert test["id"] == test_id
            assert test["components"] == group["components"]
            assert test["type"] in group["type"].split(", ")


def test_groups_follow_first_appearance():
    tests = [
        {"id": 0, "type": "B", "components": {"Redis"}},
        {"id": 1, "type": "A", "components": set()},
        {"id": 2, "type": "C", "components": {"Redis"}},
        {"id": 3, "type": "B", "components": {"Redis"}},
    ]
    groups = group_tests(tests)
    assert [g["components"] for g in groups] == [{"Redis"}, set()]
    assert groups[0]["test_ids"] == [0, 2, 3]
    assert groups[0]["member_indices"] == [1, 3, 4]
    assert groups[0]["type"] == "B, C"


def test_group_does_not_share_component_sets_with_tests():
    tests, _ = _instance(10, 2)
    groups = group_tests(tests)
    groups[0]["components"].add("Extra")
    assert all("Extra" not in t["components"] for t in tests)


def test_grouped_matrix_matches_full_matrix_entries():
    tests, services = _instance(150, 3)
    full, _ = build_cost_matrix(tests, services)
    grouped, nodes = build_grouped_cost_matrix(tests, services)

    representatives = [0] + [node["member_indices"][0] for node in nodes[1:]]
    np.testing.assert_array_equal(grouped, full[np.ix_(representatives, representatives)])


@pytest.mark.parametrize("seed", range(5))
def test_expanded_route_is_valid_and_has_same_cost(seed):
    tests, services = _instance(120, seed)
    full, _ = build_cost_matrix(tests, services)
    grouped, nodes = build_grouped_cost_matrix(tests, services)

    for result in (random_order(grouped, seed=seed), nearest_neighbour(grouped),
                   two_opt(grouped), or_opt(grouped)):
        route = expand_route(result.route, nodes)
        assert is_valid_route(route, len(tests) + 1)
        assert make_route_result(route, full).cost == pytest.approx(result.cost)


def test_expanded_route_keeps_groups_contiguous():
    tests, services = _instance(300, 4)
    grouped, nodes = build_grouped_cost_matrix(tests, services)
    route = expand_route(or_opt(grouped).route, nodes)
    configurations = [frozenset(tests[index - 1]["components"]) for index in route[1:]]
    assert len([key for key, _ in groupby(configurations)]) == len(nodes) - 1


@pytest.mark.parametrize("seed", range(6))
def test_grouping_preserves_optimal_cost(seed):
    tests, services = _instance(7, seed, extended=False)
    full, _ = build_cost_matrix(tests, services)
    grouped, _ = build_grouped_cost_matrix(tests, services)
    assert grouped.shape[0] <= full.shape[0]
    assert _brute_force_optimum(grouped) == _brute_force_optimum(full)


def test_grouped_local_search_is_not_worse_than_ungrouped_or_opt():
    # Or-opt on individual tests gets stuck behind large identical blocks;
    # on groups it moves whole blocks.
    tests, services = _instance(300, 5)
    full, _ = build_cost_matrix(tests, services)
    grouped, nodes = build_grouped_cost_matrix(tests, services)
    ungrouped = or_opt(full, initial_route=original_order(full).route)
    on_groups = make_route_result(expand_route(or_opt(grouped).route, nodes), full)
    assert on_groups.cost <= ungrouped.cost


def test_empty_suite():
    matrix, nodes = build_grouped_cost_matrix([])
    assert matrix.shape == (1, 1)
    assert group_tests([]) == []
    assert expand_route([0], nodes) == [0]


@pytest.mark.parametrize("route", [[1, 0], [0, 1, 1], [0, 5]])
def test_expand_route_rejects_invalid_grouped_route(route):
    tests, services = _instance(30, 6)
    _, nodes = build_grouped_cost_matrix(tests, services)
    with pytest.raises(ValueError):
        expand_route(route, nodes)
