"""Notifications sent through RabbitMQ."""

import string

import pytest


@pytest.mark.services("RabbitMQ")
def test_email_queue(rabbitmq, uid):
    queue = f"emails-{uid}"
    rabbitmq.queue_declare(queue)
    for address in ("ana@example.com", "ben@example.com"):
        rabbitmq.basic_publish(exchange="", routing_key=queue, body=address)
    assert rabbitmq.queue_declare(queue, passive=True).method.message_count == 2


@pytest.mark.services("RabbitMQ", "Redis")
def test_notification_dedup(rabbitmq, redis_client, uid):
    queue = f"push-{uid}"
    rabbitmq.queue_declare(queue)
    for message_id in ("m1", "m1", "m2"):
        if redis_client.set(f"seen:{uid}:{message_id}", 1, nx=True, ex=60):
            rabbitmq.basic_publish(exchange="", routing_key=queue, body=message_id)
    assert rabbitmq.queue_declare(queue, passive=True).method.message_count == 2


@pytest.mark.services("PostgreSQL", "RabbitMQ")
def test_notification_log(postgres, rabbitmq, uid):
    table, queue = f"sent_{uid}", f"sms-{uid}"
    rabbitmq.queue_declare(queue)
    rabbitmq.basic_publish(exchange="", routing_key=queue, body="hello")
    _, _, body = rabbitmq.basic_get(queue, auto_ack=True)
    postgres.execute(f"CREATE TABLE {table} (body TEXT)")
    postgres.execute(f"INSERT INTO {table} VALUES (%s)", (body.decode(),))
    assert postgres.execute(f"SELECT body FROM {table}").fetchone()[0] == "hello"


def test_template_render_util():
    template = string.Template("Hello $name, your order $order is ready.")
    assert template.substitute(name="Ana", order=42) == "Hello Ana, your order 42 is ready."
