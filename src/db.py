"""Database connections and shared embedding model access."""

import os
from functools import lru_cache
from typing import Any

import psycopg
from pgvector.psycopg import register_vector

DATABASE_URL = "postgresql://finsight:finsight_dev@localhost:5432/finsight"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def get_conn() -> psycopg.Connection[Any]:
    """Open a PostgreSQL connection and register pgvector value adaptation."""
    conn = psycopg.connect(os.getenv("DATABASE_URL", DATABASE_URL))
    register_vector(conn)
    return conn


@lru_cache(maxsize=1)
def get_embed_model() -> Any:
    """Load the report embedding model once for this process."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)
