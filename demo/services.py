"""Demo services as Docker containers: definitions, setup and teardown.

Each service of the model is one container. The two operations whose time is
measured, and which the cost model calls ``setup`` and ``teardown``, are:

- **setup**: ``docker run`` + wait until the service answers a real client
  request from the host (e.g. ``SELECT 1``, ``PING``, Kafka metadata). Pulling
  the image is *not* part of it; images are pulled beforehand
  (:func:`pull_images`).
- **teardown**: graceful ``docker stop`` (SIGTERM, up to ``STOP_TIMEOUT``
  seconds) + ``docker rm -v`` (container and its anonymous volumes).

Every container gets a fresh state, like an isolated CI job. Only containers
whose name starts with ``CONTAINER_PREFIX`` are ever touched, and host ports
are bound to 127.0.0.1 on non-default ports so that local installations of the
same services are not disturbed.

Service names match ``src.generator.services``, so measured costs can be used
directly with ``src.models.cost_matrix.build_cost_matrix``.
"""

from __future__ import annotations

import contextlib
import io
import logging
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

HOST = "127.0.0.1"
CONTAINER_PREFIX = "cicd-demo-"
READY_TIMEOUT = 180.0
"""Seconds a service may take to become ready before setup fails."""
STOP_TIMEOUT = 30
"""Seconds ``docker stop`` waits for a graceful shutdown before SIGKILL."""
PROBE_INTERVAL = 0.1
"""Seconds between readiness probes."""

PASSWORD = "demo"
DATABASE = "demo"

# Client libraries log connection errors while a service is still starting.
for _logger in ("pika",):
    logging.getLogger(_logger).setLevel(logging.CRITICAL)


@dataclass(frozen=True)
class Service:
    """One service of the cost model, run as a Docker container."""

    name: str
    image: str
    container_port: int
    host_port: int
    probe: Callable[[int], None]
    """Raises unless the service on ``host_port`` answers a real request."""
    env: dict[str, str] = field(default_factory=dict)

    @property
    def container(self) -> str:
        return CONTAINER_PREFIX + self.name.lower()

    @property
    def address(self) -> str:
        return f"{HOST}:{self.host_port}"


# --- Readiness probes ----------------------------------------------------------


def _probe_postgres(port: int) -> None:
    import psycopg

    with psycopg.connect(
        host=HOST, port=port, user="postgres", password=PASSWORD, dbname=DATABASE, connect_timeout=2
    ) as connection:
        connection.execute("SELECT 1")


def _probe_mysql(port: int) -> None:
    import pymysql

    connection = pymysql.connect(
        host=HOST, port=port, user="root", password=PASSWORD, database=DATABASE, connect_timeout=2
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
    finally:
        connection.close()


def _probe_redis(port: int) -> None:
    import redis

    client = redis.Redis(host=HOST, port=port, socket_connect_timeout=1, socket_timeout=1)
    try:
        client.ping()
    finally:
        client.close()


def _probe_kafka(port: int) -> None:
    from confluent_kafka.admin import AdminClient

    # librdkafka prints connection errors to stderr while the broker starts.
    admin = AdminClient({"bootstrap.servers": f"{HOST}:{port}", "log_level": 0})
    metadata = admin.list_topics(timeout=2)
    if not metadata.brokers:
        raise ConnectionError("Kafka returned no brokers")


def _probe_rabbitmq(port: int) -> None:
    import pika

    parameters = pika.ConnectionParameters(
        host=HOST,
        port=port,
        credentials=pika.PlainCredentials(PASSWORD, PASSWORD),
        connection_attempts=1,
        socket_timeout=2,
        blocked_connection_timeout=2,
    )
    with contextlib.redirect_stderr(io.StringIO()):
        connection = pika.BlockingConnection(parameters)
    connection.close()


# --- Catalogue -------------------------------------------------------------------

_KAFKA_ENV = {
    "KAFKA_NODE_ID": "1",
    "KAFKA_PROCESS_ROLES": "broker,controller",
    "KAFKA_LISTENERS": "INTERNAL://:19092,EXTERNAL://:9092,CONTROLLER://:9093",
    "KAFKA_ADVERTISED_LISTENERS": "INTERNAL://localhost:19092,EXTERNAL://127.0.0.1:59092",
    "KAFKA_LISTENER_SECURITY_PROTOCOL_MAP": "INTERNAL:PLAINTEXT,EXTERNAL:PLAINTEXT,CONTROLLER:PLAINTEXT",
    "KAFKA_INTER_BROKER_LISTENER_NAME": "INTERNAL",
    "KAFKA_CONTROLLER_LISTENER_NAMES": "CONTROLLER",
    "KAFKA_CONTROLLER_QUORUM_VOTERS": "1@localhost:9093",
    "KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR": "1",
    "KAFKA_TRANSACTION_STATE_LOG_REPLICATION_FACTOR": "1",
    "KAFKA_TRANSACTION_STATE_LOG_MIN_ISR": "1",
    "KAFKA_GROUP_INITIAL_REBALANCE_DELAY_MS": "0",
    "KAFKA_NUM_PARTITIONS": "1",
}

SERVICES: dict[str, Service] = {
    service.name: service
    for service in (
        Service(
            "PostgreSQL", "postgres:16", 5432, 55432, _probe_postgres,
            {"POSTGRES_PASSWORD": PASSWORD, "POSTGRES_DB": DATABASE},
        ),
        Service(
            "MySQL", "mysql:8.0", 3306, 53306, _probe_mysql,
            {"MYSQL_ROOT_PASSWORD": PASSWORD, "MYSQL_DATABASE": DATABASE},
        ),
        Service("Redis", "redis:7-alpine", 6379, 56379, _probe_redis),
        Service("Kafka", "apache/kafka:3.9.0", 9092, 59092, _probe_kafka, _KAFKA_ENV),
        Service(
            "RabbitMQ", "rabbitmq:3.13-alpine", 5672, 55672, _probe_rabbitmq,
            {"RABBITMQ_DEFAULT_USER": PASSWORD, "RABBITMQ_DEFAULT_PASS": PASSWORD},
        ),
    )
}
"""The demo's service catalogue, keyed by model service name."""


# --- Docker operations -----------------------------------------------------------


def _docker(*args: str, check: bool = True) -> str:
    completed = subprocess.run(
        ["docker", *args], capture_output=True, text=True, check=False
    )
    if check and completed.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed.stdout.strip()


def pull_images(names: Iterable[str] = SERVICES) -> None:
    """Pull the images of the given services (not part of any measured time)."""
    for name in names:
        _docker("pull", "-q", SERVICES[name].image)


def setup(name: str) -> float:
    """Start a fresh container for ``name`` and wait until it is ready.

    Returns:
        Elapsed wall-clock seconds from ``docker run`` until the first
        successful readiness probe.

    Raises:
        TimeoutError: If the service is not ready within ``READY_TIMEOUT``.
    """
    service = SERVICES[name]
    _docker("rm", "-f", "-v", service.container, check=False)  # leftovers of a crash

    args = ["run", "-d", "--name", service.container,
            "-p", f"{HOST}:{service.host_port}:{service.container_port}"]
    for key, value in service.env.items():
        args += ["-e", f"{key}={value}"]

    started = time.perf_counter()
    _docker(*args, service.image)
    last_error: Exception | None = None
    while time.perf_counter() - started < READY_TIMEOUT:
        try:
            service.probe(service.host_port)
            return time.perf_counter() - started
        except Exception as error:  # noqa: BLE001 - any failure means "not ready yet"
            last_error = error
            time.sleep(PROBE_INTERVAL)
    raise TimeoutError(f"{name} not ready after {READY_TIMEOUT:.0f} s: {last_error}")


def teardown(name: str) -> float:
    """Stop and remove the container of ``name``; return elapsed seconds."""
    service = SERVICES[name]
    started = time.perf_counter()
    _docker("stop", "-t", str(STOP_TIMEOUT), service.container)
    _docker("rm", "-v", service.container)
    return time.perf_counter() - started


def remove_all() -> None:
    """Force-remove every demo container (cleanup after a crash; not timed)."""
    ids = _docker("ps", "-aq", "--filter", f"name=^{CONTAINER_PREFIX}").split()
    if ids:
        _docker("rm", "-f", "-v", *ids)
