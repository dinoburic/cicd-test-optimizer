"""Service catalogue, setup/teardown costs and test category profiles.

The default values are copied unchanged from ``TestGenerator`` in
``NASP_test_generator.ipynb`` so that extracted code reproduces the original
prototype. Costs are synthetic, abstract units.
"""

from __future__ import annotations

from typing import TypedDict


class ServiceCost(TypedDict):
    """Setup and teardown cost of a single service."""

    setup: float
    teardown: float


class TestProfile(TypedDict):
    """A test category: selection probability, required and optional services."""

    name: str
    prob: float
    req: list[str]
    opt: list[str]


TestProfile.__test__ = False  # type: ignore[attr-defined]  # not a pytest test class


DEFAULT_SERVICES: dict[str, ServiceCost] = {
    "PostgreSQL": {"setup": 20, "teardown": 5},
    "Redis": {"setup": 10, "teardown": 3},
    "Kafka": {"setup": 30, "teardown": 10},
    "Selenium": {"setup": 40, "teardown": 15},
    "Auth": {"setup": 15, "teardown": 5},
    "Storage": {"setup": 25, "teardown": 8},
}
"""Default services with asymmetric (setup, teardown) costs."""

DEFAULT_TEST_PROFILES: list[TestProfile] = [
    {"name": "Unit Test", "prob": 0.30, "req": [], "opt": []},
    {"name": "API Test", "prob": 0.25, "req": ["PostgreSQL"], "opt": ["Redis"]},
    {"name": "Integration", "prob": 0.20, "req": ["PostgreSQL"], "opt": ["Redis", "Kafka"]},
    {"name": "E2E Test", "prob": 0.15, "req": ["PostgreSQL", "Selenium", "Auth"], "opt": []},
    {"name": "Messaging Test", "prob": 0.05, "req": ["Kafka"], "opt": ["PostgreSQL"]},
    {"name": "Storage Test", "prob": 0.05, "req": ["Storage"], "opt": ["Kafka"]},
]
"""Default test categories, in the same order as the original notebook.

The order matters for reproducibility: category selection uses
``random.choices`` over this list.
"""

DEFAULT_OPTIONAL_PROBABILITY: float = 0.5
"""Probability that each optional service of a category is included."""
