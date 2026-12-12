"""Client fixtures for the demo suite.

Every fixture connects to a service that the environment plugin
(``demo.env_plugin``) has started for the test. A test that uses a service
without declaring it in ``@pytest.mark.services`` fails whenever the service
happens to be down, so passing runs in every order also check that the
plugin switches environments correctly.
"""

from __future__ import annotations

import time
import uuid

import pytest

from demo.services import DATABASE, HOST, PASSWORD, SERVICES

pytest_plugins = ["demo.env_plugin"]


@pytest.fixture
def uid() -> str:
    """Unique suffix for tables, keys, topics and queues of one test."""
    return uuid.uuid4().hex[:8]


@pytest.fixture
def postgres():
    import psycopg

    with psycopg.connect(
        host=HOST, port=SERVICES["PostgreSQL"].host_port, user="postgres",
        password=PASSWORD, dbname=DATABASE, autocommit=True,
    ) as connection:
        yield connection


@pytest.fixture
def mysql():
    import pymysql

    connection = pymysql.connect(
        host=HOST, port=SERVICES["MySQL"].host_port, user="root",
        password=PASSWORD, database=DATABASE, autocommit=True,
    )
    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture
def redis_client():
    import redis

    client = redis.Redis(host=HOST, port=SERVICES["Redis"].host_port, decode_responses=True)
    try:
        yield client
    finally:
        client.close()


class KafkaHelper:
    """Create a topic, produce to it and read it back from the beginning."""

    def __init__(self) -> None:
        from confluent_kafka import Producer
        from confluent_kafka.admin import AdminClient

        self.config = {"bootstrap.servers": SERVICES["Kafka"].address, "log_level": 0}
        self.admin = AdminClient(self.config)
        self.producer = Producer(self.config)

    def create_topic(self, topic: str) -> None:
        from confluent_kafka.admin import NewTopic

        futures = self.admin.create_topics([NewTopic(topic, num_partitions=1, replication_factor=1)])
        futures[topic].result(timeout=15)

    def produce(self, topic: str, *values: str) -> None:
        for value in values:
            self.producer.produce(topic, value.encode())
        assert self.producer.flush(15) == 0, "messages not delivered"

    def consume(self, topic: str, count: int, timeout: float = 15.0) -> list[str]:
        from confluent_kafka import OFFSET_BEGINNING, Consumer, TopicPartition

        consumer = Consumer(self.config | {"group.id": f"demo-{topic}", "enable.auto.commit": False})
        consumer.assign([TopicPartition(topic, 0, OFFSET_BEGINNING)])
        received: list[str] = []
        deadline = time.monotonic() + timeout
        try:
            while len(received) < count and time.monotonic() < deadline:
                message = consumer.poll(0.5)
                if message is not None and not message.error():
                    received.append(message.value().decode())
        finally:
            consumer.close()
        return received


@pytest.fixture
def kafka() -> KafkaHelper:
    return KafkaHelper()


@pytest.fixture
def rabbitmq():
    import pika

    connection = pika.BlockingConnection(pika.ConnectionParameters(
        host=HOST, port=SERVICES["RabbitMQ"].host_port,
        credentials=pika.PlainCredentials(PASSWORD, PASSWORD),
    ))
    channel = connection.channel()
    # Publisher confirms: basic_publish returns only after the broker has
    # accepted the message, so queue counts right after publishing are exact.
    channel.confirm_delivery()
    try:
        yield channel
    finally:
        connection.close()
