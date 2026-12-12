"""pytest plugin that runs the demo suite in a chosen order with real environments.

Tests declare the Docker services they need with a marker::

    @pytest.mark.services("PostgreSQL", "Redis")
    def test_user_session_cached(postgres, redis_client): ...

Before each test the plugin switches the environment, exactly as the cost
model assumes: services the next test does not need are torn down, missing
ones are set up (one after another), shared ones stay running. Every setup,
teardown and test is recorded on a timeline. Services still running after the
last test are torn down as a separate ``cleanup`` phase, which the open-path
model does not count.

Options:

``--order-file PATH``
    JSON list of test node ids; the tests run in exactly this order.
``--collect-services PATH``
    Write every test and its services, in collection (original) order, to JSON.
``--timeline PATH``
    Write the timeline and a summary of the run to JSON.

Loaded by ``demo/suite/conftest.py``; run e.g.::

    pytest demo/suite --order-file order.json --timeline timeline.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from demo import services as docker_services

MARKER = "services"


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("cicd-demo", "environment-aware test ordering")
    group.addoption("--order-file", type=Path, help="JSON list of node ids to run, in order")
    group.addoption("--collect-services", type=Path, help="write tests and their services to JSON")
    group.addoption("--timeline", type=Path, help="write the run's timeline to JSON")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", f"{MARKER}(*names): Docker services the test needs")
    if not config.option.collectonly:
        config.pluginmanager.register(EnvironmentManager(config.option.timeline), "demo-environment")


def required_services(item: pytest.Item) -> frozenset[str]:
    marker = item.get_closest_marker(MARKER)
    names = frozenset(marker.args) if marker else frozenset()
    unknown = names - set(docker_services.SERVICES)
    if unknown:
        raise pytest.UsageError(f"{item.nodeid}: unknown services {sorted(unknown)}")
    return names


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    collect_path = config.option.collect_services
    if collect_path:
        tests = [
            {"nodeid": item.nodeid, "name": item.name, "services": sorted(required_services(item))}
            for item in items
        ]
        collect_path.parent.mkdir(parents=True, exist_ok=True)
        collect_path.write_text(json.dumps(tests, indent=2) + "\n")

    order_path = config.option.order_file
    if order_path:
        order = json.loads(order_path.read_text())
        by_id = {item.nodeid: item for item in items}
        if sorted(order) != sorted(by_id):
            missing = sorted(set(by_id) - set(order))
            extra = sorted(set(order) - set(by_id))
            raise pytest.UsageError(f"order file does not match the suite: missing={missing} extra={extra}")
        items[:] = [by_id[nodeid] for nodeid in order]


class EnvironmentManager:
    """Switches Docker services between tests and records the timeline."""

    def __init__(self, timeline_path: Path | None):
        self.timeline_path = timeline_path
        self.active: set[str] = set()
        self.events: list[dict] = []
        self.order: list[str] = []
        self.outcomes: dict[str, str] = {}
        self.start = 0.0

    def _now(self) -> float:
        return time.perf_counter() - self.start

    def _record(self, kind: str, name: str, started: float, phase: str, test: str | None) -> None:
        self.events.append(
            {"kind": kind, "name": name, "start": round(started, 4),
             "end": round(self._now(), 4), "phase": phase, "test": test}
        )

    def _teardown(self, name: str, phase: str, test: str | None) -> None:
        started = self._now()
        docker_services.teardown(name)
        self.active.discard(name)
        self._record("teardown", name, started, phase, test)

    def _setup(self, name: str, test: str) -> None:
        started = self._now()
        try:
            docker_services.setup(name)
        except Exception:
            docker_services.remove_all()  # unknown state: start from scratch
            self.active.clear()
            raise
        self.active.add(name)
        self._record("setup", name, started, "switch", test)

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionstart(self, session: pytest.Session) -> None:
        docker_services.remove_all()  # leftovers of an interrupted run; not timed
        self.start = time.perf_counter()

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        required = required_services(item)
        self.order.append(item.nodeid)
        for name in sorted(self.active - required):
            self._teardown(name, "switch", item.nodeid)
        for name in sorted(required - self.active):
            self._setup(name, item.nodeid)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item: pytest.Item):
        started = self._now()
        try:
            return (yield)
        finally:
            self._record("test", item.nodeid, started, "test", item.nodeid)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call" or report.outcome != "passed":
            self.outcomes.setdefault(report.nodeid, report.outcome)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        for name in sorted(self.active):
            self._teardown(name, "cleanup", None)
        total = self._now()
        if not self.timeline_path:
            return

        def seconds(kinds: tuple[str, ...], phase: str) -> float:
            return round(sum(e["end"] - e["start"] for e in self.events
                             if e["kind"] in kinds and e["phase"] == phase), 4)

        summary = {
            "switching_s": seconds(("setup", "teardown"), "switch"),
            "tests_s": seconds(("test",), "test"),
            "cleanup_s": seconds(("teardown",), "cleanup"),
            "total_s": round(total, 4),
            "passed": sum(outcome == "passed" for outcome in self.outcomes.values()),
            "failed": sum(outcome != "passed" for outcome in self.outcomes.values()),
        }
        self.timeline_path.parent.mkdir(parents=True, exist_ok=True)
        self.timeline_path.write_text(json.dumps(
            {"order": self.order, "summary": summary, "events": self.events}, indent=2) + "\n")
