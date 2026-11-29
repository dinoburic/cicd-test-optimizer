"""Reproducible synthetic test-suite generation.

Extracted from ``TestGenerator`` in ``NASP_test_generator.ipynb``. The
generation logic is unchanged; the only difference is that randomness comes
from a dedicated ``random.Random`` instance created from a configurable seed
instead of the global ``random`` module.

For a given seed and the default catalogue, the output is identical to
running the original notebook after ``random.seed(seed)``.

Test categories may also contain ``one_of`` groups of alternative services
(see ``src.generator.services``), which the original notebook did not have.
"""

from __future__ import annotations

import copy
import itertools
import random
from collections.abc import Mapping, Sequence
from typing import Optional

import numpy as np

from src.generator.services import (
    DEFAULT_OPTIONAL_PROBABILITY,
    DEFAULT_SERVICES,
    DEFAULT_TEST_PROFILES,
    ServiceCost,
    TestProfile,
)
from src.models import cost_matrix
from src.models.test_case import TestCase


def generate_test_suite(
    n: int,
    seed: Optional[int] = None,
    profiles: Sequence[TestProfile] = DEFAULT_TEST_PROFILES,
    optional_probability: float = DEFAULT_OPTIONAL_PROBABILITY,
    rng: Optional[random.Random] = None,
) -> list[TestCase]:
    """Generate ``n`` synthetic tests.

    Each test picks a category according to the profile weights, takes all
    required services of that category, picks exactly one service from each
    ``one_of`` group (uniformly), and includes each optional service
    independently with probability ``optional_probability``.

    Args:
        n: Number of tests to generate (ids ``0..n-1``).
        seed: Random seed; ``None`` gives non-deterministic output.
        profiles: Test categories with weights and service lists.
        optional_probability: Inclusion probability of each optional service.
        rng: Random generator to use instead of creating one from ``seed``.

    Returns:
        A list of ``{"id", "type", "components"}`` dictionaries.

    Raises:
        ValueError: If ``n`` is negative, ``optional_probability`` is outside
            ``[0, 1]``, or the profiles are invalid (see
            :func:`validate_profiles`).
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    _validate_optional_probability(optional_probability)
    validate_profiles(profiles)
    if rng is None:
        rng = random.Random(seed)

    weights = [profile["prob"] for profile in profiles]
    tests: list[TestCase] = []

    for test_id in range(n):
        profile = rng.choices(profiles, weights=weights)[0]
        components = set(profile["req"])
        # Profiles without one_of draw no extra random numbers, so the default
        # catalogue still reproduces the original notebook exactly.
        for alternatives in profile.get("one_of", []):
            components.add(rng.choice(alternatives))
        for optional_service in profile["opt"]:
            if rng.random() < optional_probability:
                components.add(optional_service)
        tests.append({"id": test_id, "type": profile["name"], "components": components})

    return tests


def validate_profiles(
    profiles: Sequence[TestProfile],
    services: Optional[Mapping[str, ServiceCost]] = None,
) -> None:
    """Check that test categories are well-formed.

    Args:
        profiles: Test categories to check.
        services: If given, every referenced service must be in this catalogue.

    Raises:
        ValueError: If there are no profiles, a name is repeated, a weight is
            negative, all weights are zero, a ``one_of`` group is empty, or a
            service is not in ``services``.
    """
    if not profiles:
        raise ValueError("at least one test profile is required")

    names = [profile["name"] for profile in profiles]
    if len(set(names)) != len(names):
        raise ValueError(f"profile names must be unique, got {names}")

    for profile in profiles:
        if profile["prob"] < 0:
            raise ValueError(f"profile {profile['name']!r} has a negative weight")
        for group in profile.get("one_of", []):
            if not group:
                raise ValueError(f"profile {profile['name']!r} has an empty one_of group")
        if services is not None:
            unknown = _profile_services(profile) - set(services)
            if unknown:
                raise ValueError(
                    f"profile {profile['name']!r} uses unknown services: {sorted(unknown)}"
                )

    if sum(profile["prob"] for profile in profiles) <= 0:
        raise ValueError("at least one profile must have a positive weight")


def possible_configurations(
    profiles: Sequence[TestProfile],
    optional_probability: float = DEFAULT_OPTIONAL_PROBABILITY,
) -> set[frozenset[str]]:
    """Return every service configuration the profiles can generate.

    Profiles with zero weight are ignored. Optional services are only
    enumerated when ``0 < optional_probability < 1``; at 0 they never appear
    and at 1 they always appear.

    Useful for RQ3: the result's size is the maximum number of distinct
    configurations, regardless of how many tests are generated.
    """
    _validate_optional_probability(optional_probability)
    configurations: set[frozenset[str]] = set()

    for profile in profiles:
        if profile["prob"] <= 0:
            continue
        base = set(profile["req"])
        if optional_probability == 1:
            base |= set(profile["opt"])
            optional_subsets: list[tuple[str, ...]] = [()]
        elif optional_probability == 0:
            optional_subsets = [()]
        else:
            optional = profile["opt"]
            optional_subsets = [
                subset
                for size in range(len(optional) + 1)
                for subset in itertools.combinations(optional, size)
            ]
        for choice in itertools.product(*profile.get("one_of", [])):
            for subset in optional_subsets:
                configurations.add(frozenset(base | set(choice) | set(subset)))

    return configurations


def count_distinct_configurations(tests: Sequence[TestCase]) -> int:
    """Return the number of distinct service configurations in a test suite."""
    return len({frozenset(test["components"]) for test in tests})


def _profile_services(profile: TestProfile) -> set[str]:
    services = set(profile["req"]) | set(profile["opt"])
    for group in profile.get("one_of", []):
        services |= set(group)
    return services


def _validate_optional_probability(optional_probability: float) -> None:
    if not 0 <= optional_probability <= 1:
        raise ValueError(
            f"optional_probability must be in [0, 1], got {optional_probability}"
        )


class TestGenerator:
    """Object-oriented interface compatible with the original notebook class.

    Keeps the attribute and method names of ``NASP_test_generator.ipynb``
    (``components``, ``test_profiles``, ``generate_test_suite``,
    ``calculate_transition_cost``, ``build_cost_matrix``) and adds a ``seed``.
    Successive ``generate_test_suite`` calls continue the same random stream.
    """

    __test__ = False  # not a pytest test class despite the name

    def __init__(
        self,
        seed: Optional[int] = None,
        services: Optional[Mapping[str, ServiceCost]] = None,
        test_profiles: Optional[Sequence[TestProfile]] = None,
        optional_probability: float = DEFAULT_OPTIONAL_PROBABILITY,
    ) -> None:
        """Create a generator; defaults reproduce the original notebook values.

        Pass ``services=EXTENDED_SERVICES`` and
        ``test_profiles=EXTENDED_TEST_PROFILES`` (or a custom catalogue) for
        more services and categories.

        Raises:
            ValueError: If the profiles are invalid or use services missing
                from ``services``.
        """
        self.seed = seed
        self.rng = random.Random(seed)
        self.components: dict[str, ServiceCost] = copy.deepcopy(
            dict(services if services is not None else DEFAULT_SERVICES)
        )
        self.test_profiles: list[TestProfile] = copy.deepcopy(
            list(test_profiles if test_profiles is not None else DEFAULT_TEST_PROFILES)
        )
        self.optional_probability = optional_probability
        _validate_optional_probability(optional_probability)
        validate_profiles(self.test_profiles, self.components)

    def generate_test_suite(self, n: int) -> list[TestCase]:
        """Generate ``n`` tests using this generator's random stream."""
        return generate_test_suite(
            n,
            profiles=self.test_profiles,
            optional_probability=self.optional_probability,
            rng=self.rng,
        )

    def calculate_transition_cost(self, test_a: TestCase, test_b: TestCase) -> float:
        """Return the cost of switching from ``test_a`` to ``test_b``."""
        return cost_matrix.calculate_transition_cost(
            test_a["components"], test_b["components"], self.components
        )

    def build_cost_matrix(self, tests: Sequence[TestCase]) -> tuple[np.ndarray, list[TestCase]]:
        """Return ``(matrix, all_nodes)`` with the START node at index 0."""
        return cost_matrix.build_cost_matrix(tests, self.components)
