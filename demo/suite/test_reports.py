"""Reports on the analytics database (MySQL)."""

import datetime

import pytest


@pytest.mark.services("MySQL")
def test_daily_report(mysql, uid):
    table = f"sales_{uid}"
    with mysql.cursor() as cursor:
        cursor.execute(f"CREATE TABLE {table} (day DATE, amount INT)")
        cursor.executemany(
            f"INSERT INTO {table} VALUES (%s, %s)",
            [("2026-12-01", 10), ("2026-12-01", 5), ("2026-12-02", 7)],
        )
        cursor.execute(f"SELECT day, SUM(amount) FROM {table} GROUP BY day ORDER BY day")
        rows = [(str(day), int(total)) for day, total in cursor.fetchall()]
    assert rows == [("2026-12-01", 15), ("2026-12-02", 7)]


@pytest.mark.services("MySQL", "Redis")
def test_report_cache(mysql, redis_client, uid):
    table, key = f"visits_{uid}", f"report:{uid}"
    with mysql.cursor() as cursor:
        cursor.execute(f"CREATE TABLE {table} (page VARCHAR(20))")
        cursor.executemany(f"INSERT INTO {table} VALUES (%s)", [("home",), ("home",), ("cart",)])
        cursor.execute(f"SELECT COUNT(*) FROM {table} WHERE page = 'home'")
        redis_client.set(key, cursor.fetchone()[0])
    assert redis_client.get(key) == "2"


def test_report_date_range_util():
    start, end = datetime.date(2026, 12, 1), datetime.date(2026, 12, 7)
    days = [start + datetime.timedelta(days=i) for i in range((end - start).days + 1)]
    assert len(days) == 7 and days[-1] == end


@pytest.mark.services("MySQL", "Kafka")
def test_report_stream(mysql, kafka, uid):
    table, topic = f"report_rows_{uid}", f"reports-{uid}"
    with mysql.cursor() as cursor:
        cursor.execute(f"CREATE TABLE {table} (line VARCHAR(20))")
        cursor.executemany(f"INSERT INTO {table} VALUES (%s)", [("a",), ("b",), ("c",)])
        cursor.execute(f"SELECT line FROM {table} ORDER BY line")
        lines = [row[0] for row in cursor.fetchall()]
    kafka.create_topic(topic)
    kafka.produce(topic, *lines)
    assert kafka.consume(topic, 3) == lines
