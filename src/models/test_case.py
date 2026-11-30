"""Test case and START node representation.

Groups of tests with identical configurations are in ``src.models.grouping``.

Tests are plain dictionaries, matching the format used by
``NASP_test_generator.ipynb``::

    {"id": 0, "type": "API Test", "components": {"PostgreSQL", "Redis"}}

The START node uses the same shape with ``id == "START"`` and an empty
component set (empty execution environment).
"""

from __future__ import annotations

from typing import TypedDict, Union


class TestCase(TypedDict):
    """A generated test (or the START node) and its required services."""

    id: Union[int, str]
    type: str
    components: set[str]


TestCase.__test__ = False  # type: ignore[attr-defined]  # not a pytest test class


START_NODE_ID = "START"
"""Identifier of the START node; it always has matrix index 0."""


def create_start_node() -> TestCase:
    """Return a new START node representing an empty execution environment."""
    return {"id": START_NODE_ID, "type": START_NODE_ID, "components": set()}
