"""Caching, rate limiting and feature flags on Redis."""

import pytest


@pytest.mark.services("Redis")
def test_rate_limiter(redis_client, uid):
    key = f"rate:{uid}"
    allowed = 0
    for _ in range(5):
        count = redis_client.incr(key)
        redis_client.expire(key, 60)
        allowed += count <= 3
    assert allowed == 3


@pytest.mark.services("PostgreSQL", "Redis")
def test_feature_flags(postgres, redis_client, uid):
    table, key = f"flags_{uid}", f"flags:{uid}"
    postgres.execute(f"CREATE TABLE {table} (name TEXT, enabled BOOLEAN)")
    postgres.execute(f"INSERT INTO {table} VALUES ('dark_mode', true), ('beta', false)")
    flags = {name: int(enabled) for name, enabled in postgres.execute(f"SELECT name, enabled FROM {table}")}
    redis_client.hset(key, mapping=flags)
    assert redis_client.hgetall(key) == {"dark_mode": "1", "beta": "0"}


@pytest.mark.services("Redis")
def test_leaderboard(redis_client, uid):
    key = f"board:{uid}"
    redis_client.zadd(key, {"ana": 30, "ben": 50, "cem": 40})
    assert redis_client.zrevrange(key, 0, 1) == ["ben", "cem"]


def test_ttl_util():
    assert max(0, 60 - 75) == 0 and min(3600, 10 * 60) == 600
