"""Reproducible synthetic test-suite generation.

Extracted from ``TestGenerator`` in ``NASP_test_generator.ipynb``. The
generation logic is unchanged; the only difference is that randomness comes
from a dedicated ``random.Random`` instance created from a configurable seed
instead of the global ``random`` module.

For a given seed, the output is identical to running the original notebook
after ``random.seed(seed)``.
"""

from __future__ import annotations

import copy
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

    Each test picks a category according to the profile probabilities, takes
    all required services of that category, and includes each optional
    service independently with probability ``optional_probability``.

    Args:
        n: Number of tests to generate (ids ``0..n-1``).
        seed: Random seed; ``None`` gives non-deterministic output.
        profiles: Test categories with probabilities and service lists.
        optional_probability: Inclusion probability of each optional service.
        rng: Random generator to use instead of creating one from ``seed``.

    Returns:
        A list of ``{"id", "type", "components"}`` dictionaries.

    Raises:
        ValueError: If ``n`` is negative.
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if rng is None:
        rng = random.Random(seed)

    weights = [profile["prob"] for profile in profiles]
    tests: list[TestCase] = []

    for test_id in range(n):
        profile = rng.choices(profiles, weights=weights)[0]
        components = set(profile["req"])
        for optional_service in profile["opt"]:
            if rng.random() < optional_probability:
                components.add(optional_service)
        tests.append({"id": test_id, "type": profile["name"], "components": components})

    return tests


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
        """Create a generator; defaults reproduce the original notebook values."""
        self.seed = seed
        self.rng = random.Random(seed)
        self.components: dict[str, ServiceCost] = copy.deepcopy(
            dict(services if services is not None else DEFAULT_SERVICES)
        )
        self.test_profiles: list[TestProfile] = copy.deepcopy(
            list(test_profiles if test_profiles is not None else DEFAULT_TEST_PROFILES)
        )
        self.optional_probability = optional_probability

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
