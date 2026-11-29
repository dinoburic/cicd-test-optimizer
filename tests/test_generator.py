"""Tests for synthetic instance generation."""

import json
import random
from pathlib import Path

import numpy as np
import pytest

from src.generator.instance_generator import TestGenerator, generate_test_suite
from src.generator.services import DEFAULT_SERVICES, DEFAULT_TEST_PROFILES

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
