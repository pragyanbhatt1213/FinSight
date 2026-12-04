"""FastAPI endpoints for FinSight financial research."""

from decimal import Decimal
from time import perf_counter
from typing import Any, Literal

import psycopg
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from psycopg.rows import dict_row

from src.agent import run_agent
from src.db import get_conn
from src.tools import ALLOWED_FISCAL_YEARS, ALLOWED_METRICS, ALLOWED_TICKERS

app = FastAPI(title="FinSight API", version="1.0.0")


class HealthResponse(BaseModel):
    status: Literal["ok"]
    database: Literal["connected"]


class MetricsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticker: str
    fiscal_year: str
    metrics: dict[str, float | Literal["NA"]]


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)


class QueryResponse(BaseModel):
    answer: str
    citations: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]
    latency_ms: float


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Check that the API can query PostgreSQL."""
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail="Database unavailable") from error
    return HealthResponse(status="ok", database="connected")


@app.get("/metrics/{ticker}/{fiscal_year}", response_model=MetricsResponse)
def financial_metrics(ticker: str, fiscal_year: str) -> MetricsResponse:
    """Return all canonical metrics for one covered company and fiscal year."""
    ticker = ticker.upper()
    fiscal_year = fiscal_year.upper()
    if ticker not in ALLOWED_TICKERS or fiscal_year not in ALLOWED_FISCAL_YEARS:
        raise HTTPException(status_code=404, detail="Ticker or fiscal year is out of scope")

    try:
        with get_conn() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    """
                    SELECT metric, value
                    FROM financial_metrics
                    WHERE ticker = %s AND fiscal_year = %s
                    """,
                    (ticker, fiscal_year),
                )
                rows = cur.fetchall()
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail="Database unavailable") from error

    if not rows:
        raise HTTPException(status_code=404, detail="Financial metrics not found")

    values = {row["metric"]: row["value"] for row in rows}
    missing = set(ALLOWED_METRICS) - values.keys()
    if missing:
        raise HTTPException(
            status_code=500,
            detail=f"Financial metrics are incomplete: {', '.join(sorted(missing))}",
        )

    metrics: dict[str, float | Literal["NA"]] = {
        metric: (
            "NA"
            if values[metric] is None
            else float(Decimal(values[metric]))
        )
        for metric in ALLOWED_METRICS
    }
    return MetricsResponse(ticker=ticker, fiscal_year=fiscal_year, metrics=metrics)


@app.post("/query", response_model=QueryResponse)
def query_agent(request: QueryRequest) -> QueryResponse:
    """Answer a financial research question and report evidence and latency."""
    started = perf_counter()
    result = run_agent(request.question)
    latency_ms = (perf_counter() - started) * 1000
    return QueryResponse(
        answer=result["answer"],
        citations=result["citations"],
        tool_trace=result["tool_trace"],
        latency_ms=latency_ms,
    )
