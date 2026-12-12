"""Domain events on Kafka and their consumers."""

import json

import pytest


@pytest.mark.services("Kafka")
def test_publish_event(kafka, uid):
    topic = f"events-{uid}"
    kafka.create_topic(topic)
    kafka.produce(topic, json.dumps({"type": "created", "id": 1}))
    assert json.loads(kafka.consume(topic, 1)[0])["type"] == "created"


@pytest.mark.services("PostgreSQL", "Kafka")
def test_event_to_db(postgres, kafka, uid):
    table, topic = f"event_log_{uid}", f"audit-{uid}"
    kafka.create_topic(topic)
    kafka.produce(topic, "login", "logout")
    postgres.execute(f"CREATE TABLE {table} (event TEXT)")
    with postgres.cursor() as cursor:
        cursor.executemany(f"INSERT INTO {table} VALUES (%s)", [(e,) for e in kafka.consume(topic, 2)])
    assert postgres.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 2


@pytest.mark.services("Kafka", "RabbitMQ")
def test_event_fanout_queue(kafka, rabbitmq, uid):
    topic, queue = f"fanout-{uid}", f"fanout-{uid}"
    kafka.create_topic(topic)
    kafka.produce(topic, "price-changed")
    rabbitmq.queue_declare(queue)
    for event in kafka.consume(topic, 1):
        rabbitmq.basic_publish(exchange="", routing_key=queue, body=event)
    _, _, body = rabbitmq.basic_get(queue, auto_ack=True)
    assert body == b"price-changed"


def test_event_schema_util():
    event = {"type": "created", "id": 1}
    assert json.loads(json.dumps(event, sort_keys=True)) == event
