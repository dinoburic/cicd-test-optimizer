"""Tests for synthetic instance generation."""

import json
import random
from pathlib import Path

import numpy as np
import pytest

from src.generator.instance_generator import (
    TestGenerator,
    count_distinct_configurations,
    generate_test_suite,
    possible_configurations,
    validate_profiles,
)
from src.generator.services import (
    DEFAULT_SERVICES,
    DEFAULT_TEST_PROFILES,
    EXTENDED_SERVICES,
    EXTENDED_TEST_PROFILES,
)
from src.models.cost_matrix import calculate_transition_cost

NOTEBOOK_PATH = (
    Path(__file__).resolve().parent.parent / "notebooks" / "NASP_test_generator.ipynb"
)
NOTEBOOK_DEMO_MARKER = "# --- TESTIRANJE GENERATORA ---"


def test_same_seed_gives_identical_suites():
    assert generate_test_suite(50, seed=42) == generate_test_suite(50, seed=42)


def test_different_seeds_give_different_suites():
    assert generate_test_suite(50, seed=1) != generate_test_suite(50, seed=2)


def test_seeded_generation_does_not_touch_global_random():
    random.seed(0)
    expected = random.random()
    random.seed(0)
    generate_test_suite(20, seed=123)
    assert random.random() == expected


def test_suite_structure_and_ids():
    tests = generate_test_suite(30, seed=7)
    assert [t["id"] for t in tests] == list(range(30))
    profile_names = {p["name"] for p in DEFAULT_TEST_PROFILES}
    for test in tests:
        assert test["type"] in profile_names
        assert isinstance(test["components"], set)
        assert test["components"] <= set(DEFAULT_SERVICES)


def test_components_respect_profile():
    profiles = {p["name"]: p for p in DEFAULT_TEST_PROFILES}
    for test in generate_test_suite(200, seed=3):
        profile = profiles[test["type"]]
        assert set(profile["req"]) <= test["components"]
        assert test["components"] <= set(profile["req"]) | set(profile["opt"])


def test_optional_probability_extremes():
    for test in generate_test_suite(100, seed=5, optional_probability=0.0):
        profile = next(p for p in DEFAULT_TEST_PROFILES if p["name"] == test["type"])
        assert test["components"] == set(profile["req"])
    for test in generate_test_suite(100, seed=5, optional_probability=1.0):
        profile = next(p for p in DEFAULT_TEST_PROFILES if p["name"] == test["type"])
        assert test["components"] == set(profile["req"]) | set(profile["opt"])


def test_empty_suite_and_negative_size():
    assert generate_test_suite(0, seed=1) == []
    with pytest.raises(ValueError):
        generate_test_suite(-1)


def test_class_is_reproducible_and_continues_stream():
    first, second = TestGenerator(seed=9), TestGenerator(seed=9)
    assert first.generate_test_suite(10) == second.generate_test_suite(10)
    # A second call continues the random stream (ids restart at 0, as in the
    # original notebook), so two calls of 10 equal one call of 20.
    combined = generate_test_suite(20, seed=9)
    fresh = TestGenerator(seed=9)
    assert fresh.generate_test_suite(10) + fresh.generate_test_suite(10) == [
        {**t, "id": t["id"] % 10} for t in combined
    ]


def test_class_does_not_share_default_dicts():
    generator = TestGenerator(seed=1)
    generator.components["Redis"]["setup"] = 999
    assert DEFAULT_SERVICES["Redis"]["setup"] == 10


def _load_original_generator_class():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][0]["source"])
    class_source = source.split(NOTEBOOK_DEMO_MARKER)[0]
    namespace: dict = {}
    exec(class_source, namespace)  # noqa: S102 - trusted project notebook
    return namespace["TestGenerator"]


@pytest.mark.skipif(not NOTEBOOK_PATH.exists(), reason="original notebook not present")
@pytest.mark.parametrize("seed", [0, 1, 42, 2026])
@pytest.mark.parametrize("n", [10, 100])
def test_matches_original_notebook_for_same_seed(seed, n):
    original = _load_original_generator_class()()
    random.seed(seed)
    original_tests = original.generate_test_suite(n)
    original_matrix, original_nodes = original.build_cost_matrix(original_tests)

    extracted = TestGenerator(seed=seed)
    tests = extracted.generate_test_suite(n)
    matrix, nodes = extracted.build_cost_matrix(tests)

    assert tests == original_tests
    assert nodes == original_nodes
    np.testing.assert_array_equal(matrix, original_matrix)


# --- Extended catalogue and configurable categories -------------------------


def _extended_generator(seed):
    return TestGenerator(
        seed=seed, services=EXTENDED_SERVICES, test_profiles=EXTENDED_TEST_PROFILES
    )


def test_extended_catalogue_is_valid():
    validate_profiles(EXTENDED_TEST_PROFILES, EXTENDED_SERVICES)
    assert sum(p["prob"] for p in EXTENDED_TEST_PROFILES) == pytest.approx(1.0)


def test_extended_catalogue_contains_specified_services():
    expected = {"PostgreSQL", "MySQL", "MongoDB", "Redis", "Memcached", "Kafka",
                "RabbitMQ", "Chrome", "Firefox", "Auth", "Storage"}
    assert set(EXTENDED_SERVICES) == expected
    for cost in EXTENDED_SERVICES.values():
        assert cost["setup"] != cost["teardown"]  # asymmetric


def test_shared_services_keep_original_costs():
    for name in set(DEFAULT_SERVICES) & set(EXTENDED_SERVICES):
        assert EXTENDED_SERVICES[name] == DEFAULT_SERVICES[name]


def test_one_of_picks_exactly_one_alternative():
    profiles = {p["name"]: p for p in EXTENDED_TEST_PROFILES}
    tests = _extended_generator(seed=1).generate_test_suite(1000)
    for test in tests:
        profile = profiles[test["type"]]
        assert set(profile["req"]) <= test["components"]
        for group in profile.get("one_of", []):
            assert len(test["components"] & set(group)) == 1
        allowed = set(profile["req"]) | set(profile["opt"])
        for group in profile.get("one_of", []):
            allowed |= set(group)
        assert test["components"] <= allowed


def test_one_of_alternatives_all_occur():
    tests = _extended_generator(seed=2).generate_test_suite(2000)
    used = set().union(*(t["components"] for t in tests))
    assert used == set(EXTENDED_SERVICES)


def test_extended_generation_is_reproducible():
    assert (_extended_generator(seed=5).generate_test_suite(200)
            == _extended_generator(seed=5).generate_test_suite(200))


def test_database_swap_costs_teardown_plus_setup():
    cost = calculate_transition_cost({"PostgreSQL", "Redis"}, {"MySQL", "Redis"},
                                     EXTENDED_SERVICES)
    assert cost == EXTENDED_SERVICES["PostgreSQL"]["teardown"] + EXTENDED_SERVICES["MySQL"]["setup"]


def test_possible_configuration_counts():
    assert len(possible_configurations(DEFAULT_TEST_PROFILES)) == 9
    assert len(possible_configurations(EXTENDED_TEST_PROFILES)) == 41


@pytest.mark.parametrize("profiles", [DEFAULT_TEST_PROFILES, EXTENDED_TEST_PROFILES],
                         ids=["default", "extended"])
def test_generated_configurations_match_possible_ones(profiles):
    tests = generate_test_suite(3000, seed=3, profiles=profiles)
    generated = {frozenset(t["components"]) for t in tests}
    assert generated == possible_configurations(profiles)
    assert count_distinct_configurations(tests) == len(generated)


def test_possible_configurations_at_probability_extremes():
    profiles = [{"name": "X", "prob": 1, "req": ["A"], "opt": ["B", "C"], "one_of": [["D", "E"]]}]
    assert possible_configurations(profiles, 0.0) == {frozenset("AD"), frozenset("AE")}
    assert possible_configurations(profiles, 1.0) == {frozenset("ABCD"), frozenset("ABCE")}
    assert len(possible_configurations(profiles, 0.5)) == 2 * 4


def test_zero_weight_profiles_are_never_generated():
    profiles = [
        {"name": "Never", "prob": 0, "req": ["A"], "opt": []},
        {"name": "Always", "prob": 1, "req": ["B"], "opt": []},
    ]
    tests = generate_test_suite(100, seed=1, profiles=profiles)
    assert {t["type"] for t in tests} == {"Always"}
    assert possible_configurations(profiles) == {frozenset("B")}


def test_custom_catalogue():
    services = {"DB1": {"setup": 5, "teardown": 1}, "DB2": {"setup": 7, "teardown": 2}}
    profiles = [{"name": "DB Test", "prob": 1, "req": [], "opt": [], "one_of": [["DB1", "DB2"]]}]
    generator = TestGenerator(seed=0, services=services, test_profiles=profiles)
    tests = generator.generate_test_suite(20)
    matrix, _ = generator.build_cost_matrix(tests)

    assert matrix.shape == (21, 21)
    # 0: same DB; 5/7: setup from START; 1/2: teardown into START (column 0);
    # 8 = DB1 -> DB2 (1 + 7); 7 = DB2 -> DB1 (2 + 5).
    assert set(np.unique(matrix)) <= {0, 1, 2, 5, 7, 8}
    assert {t["components"].pop() for t in tests} == {"DB1", "DB2"}


def test_count_distinct_configurations():
    tests = [{"id": 0, "type": "a", "components": {"X"}},
             {"id": 1, "type": "b", "components": {"X"}},
             {"id": 2, "type": "c", "components": set()}]
    assert count_distinct_configurations(tests) == 2
    assert count_distinct_configurations([]) == 0


@pytest.mark.parametrize(
    "profiles, message",
    [
        ([], "at least one"),
        ([{"name": "A", "prob": 1, "req": [], "opt": []}] * 2, "unique"),
        ([{"name": "A", "prob": -1, "req": [], "opt": []}], "negative"),
        ([{"name": "A", "prob": 0, "req": [], "opt": []}], "positive weight"),
        ([{"name": "A", "prob": 1, "req": [], "opt": [], "one_of": [[]]}], "empty one_of"),
        ([{"name": "A", "prob": 1, "req": ["Nope"], "opt": []}], "unknown services"),
    ],
)
def test_invalid_profiles_are_rejected(profiles, message):
    with pytest.raises(ValueError, match=message):
        validate_profiles(profiles, DEFAULT_SERVICES)


def test_generator_rejects_profiles_with_missing_services():
    # Default profiles use Selenium, which the extended catalogue replaces.
    with pytest.raises(ValueError, match="Selenium"):
        TestGenerator(seed=0, services=EXTENDED_SERVICES)


@pytest.mark.parametrize("probability", [-0.1, 1.5])
def test_invalid_optional_probability_is_rejected(probability):
    with pytest.raises(ValueError):
        generate_test_suite(5, seed=0, optional_probability=probability)
    with pytest.raises(ValueError):
        TestGenerator(seed=0, optional_probability=probability)
