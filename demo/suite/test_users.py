"""User accounts: storage, sessions and sign-up events."""

import hashlib

import pytest


@pytest.mark.services("PostgreSQL")
def test_create_user(postgres, uid):
    table = f"users_{uid}"
    postgres.execute(f"CREATE TABLE {table} (id SERIAL PRIMARY KEY, email TEXT UNIQUE NOT NULL)")
    postgres.execute(f"INSERT INTO {table} (email) VALUES (%s)", ("ana@example.com",))
    row = postgres.execute(f"SELECT id, email FROM {table}").fetchone()
    assert row == (1, "ana@example.com")


@pytest.mark.services("PostgreSQL", "Redis")
def test_user_session_cached(postgres, redis_client, uid):
    table = f"sessions_{uid}"
    postgres.execute(f"CREATE TABLE {table} (token TEXT PRIMARY KEY, user_id INT)")
    postgres.execute(f"INSERT INTO {table} VALUES (%s, %s)", (uid, 7))
    user_id = postgres.execute(f"SELECT user_id FROM {table} WHERE token = %s", (uid,)).fetchone()[0]
    redis_client.set(f"session:{uid}", user_id, ex=60)
    assert redis_client.get(f"session:{uid}") == "7"
    assert 0 < redis_client.ttl(f"session:{uid}") <= 60


def test_password_hash_util():
    digest = hashlib.pbkdf2_hmac("sha256", b"secret", b"salt", 1000).hex()
    assert len(digest) == 64
    assert digest == hashlib.pbkdf2_hmac("sha256", b"secret", b"salt", 1000).hex()


@pytest.mark.services("PostgreSQL", "Kafka")
def test_user_signup_event(postgres, kafka, uid):
    table, topic = f"signups_{uid}", f"user-signups-{uid}"
    postgres.execute(f"CREATE TABLE {table} (email TEXT)")
    postgres.execute(f"INSERT INTO {table} VALUES ('ana@example.com'), ('ben@example.com')")
    emails = [row[0] for row in postgres.execute(f"SELECT email FROM {table} ORDER BY email")]
    kafka.create_topic(topic)
    kafka.produce(topic, *emails)
    assert kafka.consume(topic, 2) == emails
