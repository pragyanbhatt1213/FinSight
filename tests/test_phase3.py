import json
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage

from src.agent import _SYSTEM_PROMPT, _create_llm, _is_out_of_scope, run_agent
from src.retriever import hybrid_search
from src.tools import (
    ALLOWED_METRICS,
    ALLOWED_RATIOS,
    compute_financial_ratio,
    get_financial_metric,
)


class FakeCursor:
    def __init__(self, metrics=None, dense_rows=None, sparse_rows=None):
        self.metrics = metrics or {}
        self.dense_rows = dense_rows or []
        self.sparse_rows = sparse_rows or []
        self.rows = []
        self.row = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, query, params):
        if "embedding <=> " in query:
            self.rows = self.dense_rows
        elif "tsv @@ websearch_to_tsquery" in query:
            self.rows = self.sparse_rows
        else:
            ticker, fiscal_year, metric = params
            value = self.metrics.get((ticker, fiscal_year, metric), ...)
            self.row = (
                {
                    "ticker": ticker,
                    "fiscal_year": fiscal_year,
                    "metric": metric,
                    "value": value,
                    "unit": "INR_CRORE",
                    "page_ref": 181 if fiscal_year == "FY24" else 167,
                }
                if value is not ...
                else None
            )

    def fetchone(self):
        return self.row

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self, cursor):
        self.fake_cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cursor(self, **kwargs):
        return self.fake_cursor


class FakeLLM:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if any(isinstance(message, ToolMessage) for message in messages):
            return AIMessage(content="TCS revenue was retrieved from its FY24 report.")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_financial_metric",
                    "args": {
                        "ticker": "TCS",
                        "fiscal_year": "FY24",
                        "metric": "revenue_from_operations",
                    },
                    "id": "metric-call",
                    "type": "tool_call",
                }
            ],
        )


def _chunk(chunk_id):
    return {
        "chunk_id": chunk_id,
        "ticker": "ANGELONE",
        "fiscal_year": "FY25",
        "section": "mda",
        "page_number": 48,
        "pdf_file": "angelone_fy25.pdf",
        "content": f"Report passage {chunk_id}",
    }


class FakeEmbedding(list):
    def tolist(self):
        return list(self)


class Phase3Tests(unittest.TestCase):
    def test_gemini_is_default_when_gemini_key_is_available(self):
        env = {
            "LLM_PROVIDER": None,
            "LLM_MODEL": None,
            "GEMINI_API_KEY": "test-key",
            "GOOGLE_API_KEY": None,
        }
        client = Mock()
        with (
            patch(
                "src.agent.os.getenv",
                side_effect=lambda key, default=None: (
                    env[key] if env.get(key) is not None else default
                ),
            ),
            patch("langchain_google_genai.ChatGoogleGenerativeAI", return_value=client) as factory,
        ):
            result = _create_llm()

        self.assertIs(result, client)
        factory.assert_called_once_with(
            model="gemini-3.5-flash-lite",
            google_api_key="test-key",
            temperature=0,
        )

    def test_cagr_and_default_yoy_use_exact_metrics_and_sources(self):
        metrics = {
            ("TCS", "FY24", "revenue_from_operations"): Decimal("240893.00"),
            ("TCS", "FY25", "revenue_from_operations"): Decimal("255324.00"),
            ("TCS", "FY26", "revenue_from_operations"): Decimal("267021.00"),
            ("INFY", "FY24", "revenue_from_operations"): Decimal("153670.00"),
            ("INFY", "FY25", "revenue_from_operations"): Decimal("162990.00"),
            ("INFY", "FY26", "revenue_from_operations"): Decimal("178650.00"),
        }
        cursor = FakeCursor(metrics=metrics)
        with patch("src.tools.get_conn", return_value=FakeConnection(cursor)):
            cagr = compute_financial_ratio.func("cagr_revenue", "TCS", "FY24", "FY26")
            yoy_fy24 = compute_financial_ratio.func("yoy_growth", "TCS", "FY24")
            infy_yoy_fy24 = compute_financial_ratio.func("yoy_growth", "INFY", "FY24")
            yoy_fy25 = compute_financial_ratio.func("yoy_growth", "INFY", "FY25")

        self.assertEqual(cagr["value"], "5.28")
        self.assertEqual(cagr["sources"][0]["pdf_file"], "tcs_fy24.pdf")
        self.assertEqual(cagr["sources"][1]["pdf_file"], "tcs_fy26.pdf")
        self.assertEqual(yoy_fy24["end_fiscal_year"], "FY25")
        self.assertEqual(yoy_fy24["value"], "5.99")
        self.assertEqual(infy_yoy_fy24["end_fiscal_year"], "FY25")
        self.assertEqual(infy_yoy_fy24["value"], "6.06")
        self.assertEqual(yoy_fy25["end_fiscal_year"], "FY26")
        self.assertEqual(yoy_fy25["value"], "9.61")

    def test_metric_scope_and_not_applicable_operating_profit(self):
        with patch("src.tools.get_conn") as get_connection:
            outside = get_financial_metric.func("WIPRO", "FY25", "net_profit")
            self.assertEqual(outside, {"status": "OUT_OF_SCOPE"})
            get_connection.assert_not_called()

            cursor = FakeCursor(
                metrics={("ANGELONE", "FY25", "operating_profit"): None}
            )
            with patch("src.tools.get_conn", return_value=FakeConnection(cursor)):
                result = get_financial_metric.func(
                    "ANGELONE", "FY25", "operating_profit"
                )
        self.assertEqual(result["status"], "NOT_APPLICABLE")
        self.assertIn("Ind AS Division III", result["reason"])

    def test_broking_operating_margin_is_not_applicable(self):
        cursor = FakeCursor(
            metrics={
                ("ANGELONE", "FY24", "operating_profit"): None,
                ("ANGELONE", "FY24", "revenue_from_operations"): Decimal("4272.34"),
            }
        )
        with patch("src.tools.get_conn", return_value=FakeConnection(cursor)):
            result = compute_financial_ratio.func("operating_margin", "ANGELONE", "FY24")

        self.assertEqual(result["status"], "NOT_APPLICABLE")

    def test_system_prompt_requires_not_applicable_token_and_fy_mapping(self):
        prompt = " ".join(_SYSTEM_PROMPT.split())
        self.assertIn("exact token NOT_APPLICABLE", prompt)
        self.assertIn("FY2023-24 to FY24", prompt)
        self.assertIn("earlier mapped fiscal year", prompt)

    def test_invalid_metric_and_ratio_return_allowed_values(self):
        metric_result = get_financial_metric.func("TCS", "FY25", "revenue")
        ratio_result = compute_financial_ratio.func("margin", "TCS", "FY25")

        self.assertEqual(metric_result["status"], "INVALID_METRIC")
        self.assertEqual(metric_result["allowed_values"], ALLOWED_METRICS)
        self.assertEqual(ratio_result["status"], "INVALID_RATIO")
        self.assertEqual(ratio_result["allowed_values"], ALLOWED_RATIOS)

    def test_tool_schemas_enumerate_valid_metric_names(self):
        metric_schema = get_financial_metric.args_schema.model_json_schema()
        ratio_schema = compute_financial_ratio.args_schema.model_json_schema()

        self.assertEqual(
            metric_schema["properties"]["metric"]["enum"],
            ALLOWED_METRICS,
        )
        self.assertEqual(
            ratio_schema["properties"]["ratio_type"]["enum"],
            ALLOWED_RATIOS,
        )
        self.assertEqual(
            metric_schema["properties"]["ticker"]["enum"],
            ["TCS", "INFY", "ANGELONE", "MOTILALOFS"],
        )
        self.assertEqual(
            metric_schema["properties"]["fiscal_year"]["enum"],
            ["FY24", "FY25", "FY26"],
        )

    def test_hybrid_search_fuses_overlapping_ranked_chunks(self):
        cursor = FakeCursor(
            dense_rows=[_chunk("a"), _chunk("b")],
            sparse_rows=[_chunk("b"), _chunk("c")],
        )

        class FakeModel:
            def encode(self, *args, **kwargs):
                return FakeEmbedding([0.0] * 384)

        with (
            patch("src.retriever.get_embed_model", return_value=FakeModel()),
            patch("src.retriever.get_conn", return_value=FakeConnection(cursor)),
        ):
            results = hybrid_search("client funding book", ticker="ANGELONE", top_k=3)

        self.assertEqual([item["chunk_id"] for item in results], ["b", "a", "c"])
        self.assertAlmostEqual(results[0]["rrf_score"], (1 / 61) + (1 / 62))

    def test_scope_guard_refuses_company_year_and_quarter_outside_corpus(self):
        for question in (
            "What was Wipro revenue in FY25?",
            "What was TCS revenue in FY27?",
            "What was TCS revenue in FY99?",
            "What was TCS revenue in 2027?",
            "What was TCS revenue in Q1 FY25?",
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    run_agent(question)["answer"],
                    "REFUSE_OUT_OF_SCOPE",
                )

    def test_scope_guard_does_not_block_named_in_scope_benchmark_questions(self):
        benchmark_path = Path(__file__).resolve().parent.parent / "data" / "eval_questions.json"
        questions = json.loads(benchmark_path.read_text(encoding="utf-8"))["questions"]
        questions_by_id = {question["id"]: question["question"] for question in questions}
        for question_id in ("Q005", "Q012", "Q019", "Q022", "Q023", "Q024", "Q025"):
            with self.subTest(question_id=question_id):
                self.assertFalse(_is_out_of_scope(questions_by_id[question_id]))

    def test_scope_guard_still_blocks_explicit_out_of_scope_terms(self):
        for question in (
            "What was Wipro revenue in FY25?",
            "What was TCS quarterly revenue in FY25?",
            "What was TCS revenue in Q1 FY2027?",
            "What was TCS revenue in FY2026-27?",
            "What was TCS revenue in 2022?",
            "What was TCS revenue in 2023?",
        ):
            with self.subTest(question=question):
                self.assertTrue(_is_out_of_scope(question))

    def test_scope_guard_allows_in_scope_financial_terms(self):
        self.assertFalse(_is_out_of_scope("What was TCS's Debt-to-Equity ratio in FY25?"))
        self.assertFalse(
            _is_out_of_scope("How did Angel One's Client Funding Book and MTF change in FY25?")
        )

    def test_scope_guard_allows_full_fiscal_years_and_march_dates(self):
        for period in (
            "FY24",
            "FY25",
            "FY26",
            "FY2023-24",
            "FY2024-25",
            "FY2025-26",
            "FY 2023-24",
            "FY 2024-25",
            "FY 2025-26",
            "31 March 2024",
        ):
            with self.subTest(period=period):
                self.assertFalse(
                    _is_out_of_scope(f"What was TCS revenue for {period}?")
                )

    def test_scope_guard_rejects_out_of_scope_fiscal_ranges(self):
        for period in ("FY22", "FY23", "FY27", "FY2022-23", "FY2026-27", "2027", "Q1 FY2027"):
            with self.subTest(period=period):
                self.assertTrue(
                    _is_out_of_scope(f"What was TCS revenue for {period}?")
                )

    def test_agent_executes_tool_and_records_trace_and_citation(self):
        metrics = {
            ("TCS", "FY24", "revenue_from_operations"): Decimal("240893.00")
        }
        cursor = FakeCursor(metrics=metrics)
        with (
            patch("src.agent._create_llm", return_value=FakeLLM()),
            patch("src.tools.get_conn", return_value=FakeConnection(cursor)),
        ):
            result = run_agent("What was TCS revenue from operations in FY24?")

        self.assertIn("TCS revenue", result["answer"])
        self.assertEqual(result["tool_trace"][0]["name"], "get_financial_metric")
        self.assertEqual(result["tool_trace"][0]["output"]["status"], "OK")
        self.assertEqual(
            result["citations"],
            [{"pdf_file": "tcs_fy24.pdf", "page_number": 181, "ticker": "TCS",
              "fiscal_year": "FY24", "metric": "revenue_from_operations"}],
        )


if __name__ == "__main__":
    unittest.main()
