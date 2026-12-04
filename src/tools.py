"""Deterministic financial calculations and annual-report retrieval tools."""

from decimal import Decimal, ROUND_HALF_UP, localcontext
from typing import Any, Literal, Optional

from langchain_core.tools import tool
from psycopg.rows import dict_row

from src.db import get_conn
from src.retriever import hybrid_search

ALLOWED_TICKERS = {"TCS", "INFY", "ANGELONE", "MOTILALOFS"}
ALLOWED_FISCAL_YEARS = {"FY24", "FY25", "FY26"}
ALLOWED_METRICS = [
    "revenue_from_operations",
    "other_income",
    "total_income",
    "operating_profit",
    "finance_costs",
    "profit_before_tax",
    "net_profit",
    "total_debt",
    "total_equity",
    "operating_cash_flow",
]
ALLOWED_RATIOS = [
    "net_margin",
    "operating_margin",
    "roe",
    "debt_to_equity",
    "yoy_growth",
    "cagr_revenue",
]
SectionType = Literal[
    "risk_factors",
    "mda",
    "business_overview",
    "statement_pnl",
    "statement_bs",
    "statement_cf",
]
_OPERATING_PROFIT_REASON = (
    "Ind AS Division III broking/fintech entity; EBIT-based operating profit "
    "is not applicable"
)
_FY_ORDER = ("FY24", "FY25", "FY26")
_TWO_PLACES = Decimal("0.01")
_FOUR_PLACES = Decimal("0.0001")


def _validate_scope(ticker: str, fiscal_year: str) -> bool:
    return ticker.upper() in ALLOWED_TICKERS and fiscal_year.upper() in ALLOWED_FISCAL_YEARS


def _metric_row(cur: Any, ticker: str, fiscal_year: str, metric: str) -> dict[str, Any] | None:
    cur.execute(
        """
        SELECT ticker, fiscal_year, metric, value, unit, page_ref
        FROM financial_metrics
        WHERE ticker = %s AND fiscal_year = %s AND metric = %s
        """,
        (ticker, fiscal_year, metric),
    )
    return cur.fetchone()


def _source(row: dict[str, Any], ticker: str, fiscal_year: str) -> dict[str, Any]:
    return {
        "metric": row["metric"],
        "pdf_file": f"{ticker.lower()}_{fiscal_year.lower()}.pdf",
        "page_number": row["page_ref"],
    }


def _decimal_text(value: Decimal) -> str:
    return format(value, "f")


@tool
def get_financial_metric(
    ticker: Literal["TCS", "INFY", "ANGELONE", "MOTILALOFS"],
    fiscal_year: Literal["FY24", "FY25", "FY26"],
    metric: Literal[
        "revenue_from_operations",
        "other_income",
        "total_income",
        "operating_profit",
        "finance_costs",
        "profit_before_tax",
        "net_profit",
        "total_debt",
        "total_equity",
        "operating_cash_flow",
    ],
) -> dict[str, Any]:
    """Look up a canonical financial metric; use compute_financial_ratio for derived values."""
    ticker = ticker.upper()
    fiscal_year = fiscal_year.upper()
    if not _validate_scope(ticker, fiscal_year):
        return {"status": "OUT_OF_SCOPE"}
    if metric not in ALLOWED_METRICS:
        return {
            "status": "INVALID_METRIC",
            "metric": metric,
            "allowed_values": ALLOWED_METRICS,
        }

    with get_conn() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            row = _metric_row(cur, ticker, fiscal_year, metric)

    if row is None:
        return {"status": "NOT_FOUND", "ticker": ticker, "fiscal_year": fiscal_year, "metric": metric}
    if row["value"] is None:
        return {"status": "NOT_APPLICABLE", "reason": _OPERATING_PROFIT_REASON}

    return {
        "status": "OK",
        "ticker": ticker,
        "fiscal_year": fiscal_year,
        "metric": metric,
        "value": _decimal_text(row["value"]),
        "unit": row["unit"],
        "pdf_file": f"{ticker.lower()}_{fiscal_year.lower()}.pdf",
        "page_number": row["page_ref"],
    }


@tool
def compute_financial_ratio(
    ratio_type: Literal[
        "net_margin",
        "operating_margin",
        "roe",
        "debt_to_equity",
        "yoy_growth",
        "cagr_revenue",
    ],
    ticker: Literal["TCS", "INFY", "ANGELONE", "MOTILALOFS"],
    fiscal_year: Literal["FY24", "FY25", "FY26"],
    end_fiscal_year: str | None = None,
) -> dict[str, Any]:
    """Compute covered financial ratios deterministically using Decimal; YoY defaults to the next fiscal year."""
    ticker = ticker.upper()
    fiscal_year = fiscal_year.upper()
    if not _validate_scope(ticker, fiscal_year):
        return {"status": "OUT_OF_SCOPE"}
    if ratio_type not in ALLOWED_RATIOS:
        return {
            "status": "INVALID_RATIO",
            "ratio_type": ratio_type,
            "allowed_values": ALLOWED_RATIOS,
        }
    if end_fiscal_year is not None:
        end_fiscal_year = end_fiscal_year.upper()
        if end_fiscal_year not in ALLOWED_FISCAL_YEARS:
            return {"status": "OUT_OF_SCOPE"}

    if ratio_type == "cagr_revenue" and end_fiscal_year is None:
        return {"status": "INVALID_INPUT", "reason": "end_fiscal_year is required for cagr_revenue"}
    if ratio_type == "yoy_growth" and end_fiscal_year is None:
        start_index = _FY_ORDER.index(fiscal_year)
        if start_index + 1 == len(_FY_ORDER):
            return {
                "status": "OUT_OF_SCOPE",
                "reason": "No covered fiscal year follows FY26",
            }
        end_fiscal_year = _FY_ORDER[start_index + 1]

    if ratio_type in {"yoy_growth", "cagr_revenue"}:
        assert end_fiscal_year is not None
        start_index = _FY_ORDER.index(fiscal_year)
        end_index = _FY_ORDER.index(end_fiscal_year)
        if end_index <= start_index:
            return {
                "status": "INVALID_INPUT",
                "reason": "end_fiscal_year must be later than fiscal_year",
            }

    if ratio_type == "net_margin":
        numerator_metrics = ("net_profit",)
        denominator_metric = "revenue_from_operations"
        formula = "(net_profit / revenue_from_operations) * 100"
        scale = _TWO_PLACES
        unit = "%"
    elif ratio_type == "operating_margin":
        numerator_metrics = ("operating_profit",)
        denominator_metric = "revenue_from_operations"
        formula = "(operating_profit / revenue_from_operations) * 100"
        scale = _TWO_PLACES
        unit = "%"
    elif ratio_type == "roe":
        numerator_metrics = ("net_profit",)
        denominator_metric = "total_equity"
        formula = "(net_profit / total_equity) * 100"
        scale = _TWO_PLACES
        unit = "%"
    elif ratio_type == "debt_to_equity":
        numerator_metrics = ("total_debt",)
        denominator_metric = "total_equity"
        formula = "total_debt / total_equity"
        scale = _FOUR_PLACES
        unit = "x"
    else:
        numerator_metrics = ("revenue_from_operations",)
        denominator_metric = ""
        formula = (
            "((end_val - start_val) / start_val) * 100"
            if ratio_type == "yoy_growth"
            else "((end_revenue / start_revenue) ** (1 / years) - 1) * 100"
        )
        scale = _TWO_PLACES
        unit = "%"

    with get_conn() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            if ratio_type in {"yoy_growth", "cagr_revenue"}:
                revenue_metric = numerator_metrics[0]
                start_row = _metric_row(cur, ticker, fiscal_year, revenue_metric)
                end_row = _metric_row(cur, ticker, end_fiscal_year, revenue_metric)
                if start_row is None or end_row is None:
                    return {"status": "NOT_FOUND"}
                start_value = start_row["value"]
                end_value = end_row["value"]
                if start_value is None or end_value is None:
                    return {"status": "NOT_APPLICABLE"}
                if start_value == 0:
                    return {"status": "INVALID_INPUT", "reason": "Starting revenue is zero"}
                with localcontext() as context:
                    context.prec = 40
                    if ratio_type == "yoy_growth":
                        exact = (end_value - start_value) / start_value * Decimal(100)
                        calculation = (
                            f"(({_decimal_text(end_value)} - {_decimal_text(start_value)}) "
                            f"/ {_decimal_text(start_value)}) * 100"
                        )
                    else:
                        years = end_index - start_index
                        growth_factor = (end_value / start_value) ** (Decimal(1) / Decimal(years))
                        exact = (growth_factor - Decimal(1)) * Decimal(100)
                        calculation = (
                            f"(({_decimal_text(end_value)} / {_decimal_text(start_value)}) "
                            f"** (1 / {years}) - 1) * 100"
                        )
                sources = [
                    _source(start_row, ticker, fiscal_year),
                    _source(end_row, ticker, end_fiscal_year),
                ]
                inputs = {
                    f"start_{numerator_metrics[0]}": _decimal_text(start_value),
                    f"end_{numerator_metrics[0]}": _decimal_text(end_value),
                }
                result_fields = {"fiscal_year": fiscal_year, "end_fiscal_year": end_fiscal_year}
            else:
                numerator_row = _metric_row(cur, ticker, fiscal_year, numerator_metrics[0])
                if numerator_row is None:
                    return {"status": "NOT_FOUND"}
                if numerator_row["value"] is None:
                    return {"status": "NOT_APPLICABLE", "reason": _OPERATING_PROFIT_REASON}
                denominator_row = _metric_row(cur, ticker, fiscal_year, denominator_metric)
                if denominator_row is None:
                    return {"status": "NOT_FOUND"}
                if denominator_row["value"] is None:
                    return {"status": "NOT_APPLICABLE"}
                if denominator_row["value"] == 0:
                    return {"status": "INVALID_INPUT", "reason": f"{denominator_metric} is zero"}
                numerator_value = numerator_row["value"]
                denominator_value = denominator_row["value"]
                with localcontext() as context:
                    context.prec = 40
                    exact = numerator_value / denominator_value
                    if unit == "%":
                        exact *= Decimal(100)
                calculation = (
                    f"({_decimal_text(numerator_value)} / "
                    f"{_decimal_text(denominator_value)})"
                    + (" * 100" if unit == "%" else "")
                )
                sources = [
                    _source(numerator_row, ticker, fiscal_year),
                    _source(denominator_row, ticker, fiscal_year),
                ]
                inputs = {
                    numerator_metrics[0]: _decimal_text(numerator_value),
                    denominator_metric: _decimal_text(denominator_value),
                }
                result_fields = {"fiscal_year": fiscal_year}

    result = exact.quantize(scale, rounding=ROUND_HALF_UP)
    return {
        "status": "OK",
        "ratio_type": ratio_type,
        "ticker": ticker,
        **result_fields,
        "value": _decimal_text(result),
        "unit": unit,
        "formula": formula,
        "calculation": calculation,
        "inputs": inputs,
        "sources": sources,
    }


@tool
def search_annual_reports(
    query: str,
    ticker: str | None = None,
    fiscal_year: str | None = None,
    section: Optional[SectionType] = None,
) -> list[dict[str, Any]]:
    """Search report passages and return the five strongest cited excerpts."""
    if section == "risk":
        section = "risk_factors"
    passages = hybrid_search(
        query,
        ticker=ticker,
        fiscal_year=fiscal_year,
        section=section,
        top_k=5,
    )
    return [
        {
            "pdf_file": passage["pdf_file"],
            "page_number": passage["page_number"],
            "section": passage["section"],
            "rrf_score": passage["rrf_score"],
            "content": passage["content"],
        }
        for passage in passages
    ]


TOOLS = [get_financial_metric, compute_financial_ratio, search_annual_reports]
