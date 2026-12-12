"""Orders: placing, caching, queueing and exporting."""

from decimal import Decimal

import pytest


@pytest.mark.services("PostgreSQL", "RabbitMQ")
def test_place_order(postgres, rabbitmq, uid):
    table, queue = f"orders_{uid}", f"orders-{uid}"
    postgres.execute(f"CREATE TABLE {table} (id SERIAL PRIMARY KEY, total NUMERIC(10, 2))")
    order_id = postgres.execute(f"INSERT INTO {table} (total) VALUES (49.90) RETURNING id").fetchone()[0]
    rabbitmq.queue_declare(queue)
    rabbitmq.basic_publish(exchange="", routing_key=queue, body=str(order_id))
    _, _, body = rabbitmq.basic_get(queue, auto_ack=True)
    assert int(body) == order_id


def test_order_total_util():
    items = [(Decimal("19.95"), 2), (Decimal("10.00"), 1)]
    assert sum(price * quantity for price, quantity in items) == Decimal("49.90")


@pytest.mark.services("PostgreSQL", "Redis")
def test_order_cache_invalidation(postgres, redis_client, uid):
    table, key = f"order_status_{uid}", f"order:{uid}:status"
    postgres.execute(f"CREATE TABLE {table} (status TEXT)")
    postgres.execute(f"INSERT INTO {table} VALUES ('new')")
    redis_client.set(key, "new")
    postgres.execute(f"UPDATE {table} SET status = 'paid'")
    redis_client.delete(key)  # invalidate on write
    assert redis_client.get(key) is None
    assert postgres.execute(f"SELECT status FROM {table}").fetchone()[0] == "paid"


@pytest.mark.services("MySQL")
def test_order_export(mysql, uid):
    table = f"export_{uid}"
    with mysql.cursor() as cursor:
        cursor.execute(f"CREATE TABLE {table} (id INT PRIMARY KEY, total DECIMAL(10, 2))")
        cursor.executemany(f"INSERT INTO {table} VALUES (%s, %s)", [(1, "49.90"), (2, "15.00")])
        cursor.execute(f"SELECT COUNT(*), SUM(total) FROM {table}")
        assert cursor.fetchone() == (2, Decimal("64.90"))
