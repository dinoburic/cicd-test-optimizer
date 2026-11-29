"""Service catalogues, setup/teardown costs and test category profiles.

Two ready-made catalogues are provided:

- ``DEFAULT_SERVICES`` / ``DEFAULT_TEST_PROFILES``: copied unchanged from
  ``NASP_test_generator.ipynb``, so the extracted code reproduces the original
  prototype. Only 9 distinct configurations can occur.
- ``EXTENDED_SERVICES`` / ``EXTENDED_TEST_PROFILES``: the wider service set
  from the project specification (MySQL, MongoDB, Memcached, RabbitMQ,
  Chrome, Firefox, ...). Categories use ``one_of`` groups, so tests of the
  same category can need *alternative* services (e.g. PostgreSQL vs MySQL)
  and switching between them requires a real swap.

Custom catalogues are plain dictionaries and lists in the same format.

All costs are synthetic, abstract units chosen to be plausible relative to
each other; they are not measurements.
"""

from __future__ import annotations

from typing import NotRequired, TypedDict


class ServiceCost(TypedDict):
    """Setup and teardown cost of a single service."""

    setup: float
    teardown: float


class TestProfile(TypedDict):
    """A test category and the services its tests need.

    Attributes:
        name: Category name, stored as the test's ``type``.
        prob: Relative selection weight (weights need not sum to 1).
        req: Services every test of this category needs.
        opt: Services each included independently with the optional
            probability.
        one_of: Optional groups of alternatives; exactly one service is
            chosen uniformly from each group (e.g. one database).
    """

    name: str
    prob: float
    req: list[str]
    opt: list[str]
    one_of: NotRequired[list[list[str]]]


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


EXTENDED_SERVICES: dict[str, ServiceCost] = {
    # Relational and document databases
    "PostgreSQL": {"setup": 20, "teardown": 5},
    "MySQL": {"setup": 25, "teardown": 6},
    "MongoDB": {"setup": 18, "teardown": 4},
    # Caches
    "Redis": {"setup": 10, "teardown": 3},
    "Memcached": {"setup": 6, "teardown": 2},
    # Message brokers
    "Kafka": {"setup": 30, "teardown": 10},
    "RabbitMQ": {"setup": 20, "teardown": 6},
    # Browsers (for E2E tests)
    "Chrome": {"setup": 35, "teardown": 12},
    "Firefox": {"setup": 40, "teardown": 15},
    # Other infrastructure
    "Auth": {"setup": 15, "teardown": 5},
    "Storage": {"setup": 25, "teardown": 8},
}
"""Extended service set from the project specification (synthetic costs).

Services shared with ``DEFAULT_SERVICES`` keep their original costs.
``Selenium`` is replaced by the concrete browsers ``Chrome`` and ``Firefox``.
"""

_DATABASES = ["PostgreSQL", "MySQL", "MongoDB"]
_RELATIONAL_DATABASES = ["PostgreSQL", "MySQL"]

EXTENDED_TEST_PROFILES: list[TestProfile] = [
    {"name": "Unit Test", "prob": 0.25, "req": [], "opt": []},
    {"name": "API Test", "prob": 0.20, "req": [], "opt": ["Redis"], "one_of": [_DATABASES]},
    {
        "name": "Integration",
        "prob": 0.18,
        "req": [],
        "opt": ["Redis", "Kafka", "RabbitMQ"],
        "one_of": [_DATABASES],
    },
    {
        "name": "E2E Test",
        "prob": 0.12,
        "req": ["Auth"],
        "opt": ["Redis"],
        "one_of": [_RELATIONAL_DATABASES, ["Chrome", "Firefox"]],
    },
    {
        "name": "Messaging Test",
        "prob": 0.08,
        "req": [],
        "opt": ["PostgreSQL"],
        "one_of": [["Kafka", "RabbitMQ"]],
    },
    {"name": "Caching Test", "prob": 0.07, "req": [], "opt": [], "one_of": [["Redis", "Memcached"]]},
    {"name": "Storage Test", "prob": 0.05, "req": ["Storage"], "opt": ["Kafka"]},
    {"name": "Auth Test", "prob": 0.05, "req": ["Auth"], "opt": [], "one_of": [_RELATIONAL_DATABASES]},
]
"""Extended test categories using ``EXTENDED_SERVICES`` (weights sum to 1)."""
