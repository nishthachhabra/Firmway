"""
db.py – thin wrapper around psycopg2 + pgvector.

Responsibilities:
  - open / close connections
  - create the schema (idempotent)
  - bulk-upsert company rows
  - vector similarity search with optional metadata pre-filter
"""

import os
import json
import logging
from contextlib import contextmanager
from typing import Any

import psycopg2
import psycopg2.extras
from pgvector.psycopg2 import register_vector

logger = logging.getLogger(__name__)

_DSN = os.getenv("DATABASE_URL", "")

DDL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS companies (
    id              SERIAL PRIMARY KEY,
    name            TEXT NOT NULL,
    description     TEXT,
    industry        TEXT,
    size            TEXT,
    type            TEXT,
    location        TEXT,
    country         TEXT DEFAULT 'Germany',
    domain          TEXT,
    linkedin_url    TEXT,
    annual_revenue  TEXT,
    embedding       vector(1536),   -- text-embedding-3-small dimension
    UNIQUE (name, domain)
);

-- HNSW index – fast approximate nearest-neighbour at scale
CREATE INDEX IF NOT EXISTS companies_embedding_hnsw
    ON companies
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
"""


@contextmanager
def get_conn():
    """Yield a psycopg2 connection with pgvector registered, then close it."""
    conn = psycopg2.connect(_DSN)
    try:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.commit()
        register_vector(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create tables and indexes if they don't exist yet."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(DDL)
    logger.info("Database schema initialised.")


def upsert_companies(rows: list[dict[str, Any]]) -> int:
    """
    Insert company rows; skip duplicates (name + domain).
    Returns the number of rows actually inserted.
    """
    sql = """
        INSERT INTO companies
            (name, description, industry, size, type, location, country,
             domain, linkedin_url, annual_revenue, embedding)
        VALUES
            (%(name)s, %(description)s, %(industry)s, %(size)s, %(type)s,
             %(location)s, %(country)s, %(domain)s, %(linkedin_url)s,
             %(annual_revenue)s, %(embedding)s)
        ON CONFLICT (name, domain) DO NOTHING
        RETURNING id
    """
    inserted = 0
    with get_conn() as conn:
        with conn.cursor() as cur:
            for row in rows:
                cur.execute(sql, row)
                if cur.fetchone():
                    inserted += 1
    return inserted


def similarity_search(
    query_embedding: list[float],
    top_k: int = 8,
    filters: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """
    Return the top_k most similar companies to query_embedding.

    Optional filters (all ANDed):
        industry  – partial match (ILIKE)
        location  – partial match (ILIKE)
        size      – partial match (ILIKE)
        type      – exact match
        revenue   – exact match
    """
    where_clauses = ["embedding IS NOT NULL"]
    from pgvector.psycopg2 import register_vector
    import numpy as np
    params: dict[str, Any] = {"embedding": np.array(query_embedding, dtype=np.float32), "top_k": top_k}

    if filters:
        ilike_fields = ("industry", "location", "size")
        exact_fields = ("type", "annual_revenue")
        for field in ilike_fields:
            if filters.get(field):
                where_clauses.append(f"{field} ILIKE %({field})s")
                params[field] = f"%{filters[field]}%"
        for field in exact_fields:
            if filters.get(field):
                where_clauses.append(f"{field} = %({field})s")
                params[field] = filters[field]

    where = " AND ".join(where_clauses)

    sql = f"""
        SELECT
            id, name, description, industry, size, type,
            location, country, domain, linkedin_url, annual_revenue,
            1 - (embedding <=> %(embedding)s) AS similarity
        FROM companies
        WHERE {where}
        ORDER BY embedding <=> %(embedding)s
        LIMIT %(top_k)s
    """

    with get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]


def keyword_search(
    keywords: list[str],
    top_k: int = 8,
    filters: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """
    Fallback full-text search when no embedding is available.
    Searches name + description + industry using ILIKE.
    """
    if not keywords:
        return []

    keyword_clauses = []
    params: dict[str, Any] = {"top_k": top_k}
    for i, kw in enumerate(keywords[:5]):
        key = f"kw{i}"
        keyword_clauses.append(
            f"(name ILIKE %({key})s OR description ILIKE %({key})s OR industry ILIKE %({key})s)"
        )
        params[key] = f"%{kw}%"

    where_clauses = [f"({' OR '.join(keyword_clauses)})"]

    if filters:
        for field in ("industry", "location", "size"):
            if filters.get(field):
                where_clauses.append(f"{field} ILIKE %(f_{field})s")
                params[f"f_{field}"] = f"%{filters[field]}%"

    where = " AND ".join(where_clauses)

    sql = f"""
        SELECT id, name, description, industry, size, type,
               location, country, domain, linkedin_url, annual_revenue,
               1.0 AS similarity
        FROM companies
        WHERE {where}
        LIMIT %(top_k)s
    """

    with get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]
