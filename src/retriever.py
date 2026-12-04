"""Hybrid dense and full-text retrieval with reciprocal-rank fusion."""

from typing import Any

from psycopg.rows import dict_row

from src.db import get_conn, get_embed_model

_DENSE_SQL = """
    SELECT chunk_id, ticker, fiscal_year, section, page_number, pdf_file, content
    FROM document_chunks
    WHERE (%s::text IS NULL OR ticker = %s)
      AND (%s::text IS NULL OR fiscal_year = %s)
      AND (%s::text IS NULL OR section = %s)
    ORDER BY embedding <=> %s::vector ASC
    LIMIT 20
"""

_SPARSE_SQL = """
    SELECT chunk_id, ticker, fiscal_year, section, page_number, pdf_file, content
    FROM document_chunks
    WHERE (%s::text IS NULL OR ticker = %s)
      AND (%s::text IS NULL OR fiscal_year = %s)
      AND (%s::text IS NULL OR section = %s)
      AND tsv @@ websearch_to_tsquery('english', %s)
    ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('english', %s)) DESC
    LIMIT 20
"""


def hybrid_search(
    query: str,
    ticker: str | None = None,
    fiscal_year: str | None = None,
    section: str | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve report chunks through dense and sparse search, fused by RRF."""
    if top_k <= 0:
        return []

    model = get_embed_model()
    embedding = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).tolist()
    filters = (ticker, ticker, fiscal_year, fiscal_year, section, section)

    with get_conn() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(_DENSE_SQL, (*filters, embedding))
            dense_rows = cur.fetchall()
            cur.execute(_SPARSE_SQL, (*filters, query, query))
            sparse_rows = cur.fetchall()

    fused: dict[str, dict[str, Any]] = {}
    for ranked_rows in (dense_rows, sparse_rows):
        for rank, row in enumerate(ranked_rows, start=1):
            chunk_id = row["chunk_id"]
            if chunk_id not in fused:
                fused[chunk_id] = {
                    key: row[key]
                    for key in (
                        "chunk_id",
                        "ticker",
                        "fiscal_year",
                        "section",
                        "page_number",
                        "pdf_file",
                        "content",
                    )
                }
                fused[chunk_id]["rrf_score"] = 0.0
            fused[chunk_id]["rrf_score"] += 1.0 / (60 + rank)

    return sorted(
        fused.values(),
        key=lambda result: (-result["rrf_score"], result["chunk_id"]),
    )[:top_k]
