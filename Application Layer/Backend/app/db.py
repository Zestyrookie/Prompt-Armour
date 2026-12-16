"""
db.py
-----
Postgres connection pool. One pool for the whole process, opened at
startup and closed at shutdown so we don't pay a TCP + auth handshake
on every request.

Set DATABASE_URL in your environment (or a .env), e.g.
    postgresql://postgres:postgres@localhost:5432/pll_logger
"""

from __future__ import annotations

import os
from contextlib import contextmanager

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://rohitahi25@localhost:5432/pll_logger",
)

# open=False -> we open it explicitly in the FastAPI startup hook.
pool = ConnectionPool(
    conninfo=DATABASE_URL,
    min_size=1,
    max_size=10,
    open=False,
    kwargs={"row_factory": dict_row},   # rows come back as dicts, not tuples
)


def open_pool() -> None:
    pool.open()
    pool.wait(timeout=10)   # fail loudly at boot if Postgres isn't reachable


def close_pool() -> None:
    pool.close()


@contextmanager
def get_cursor():
    """
    Hands out a cursor inside a transaction. Commits on clean exit,
    rolls back if the block raises. psycopg3 handles both for us.
    """
    with pool.connection() as conn:
        with conn.cursor() as cur:
            yield cur
