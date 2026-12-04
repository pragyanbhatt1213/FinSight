import unittest
from decimal import Decimal
from unittest.mock import patch

from fastapi.testclient import TestClient

from scripts.eval import evaluate_question, extract_numbers
from src.api import app


class FakeCursor:
    def __init__(self, rows=None):
        self.rows = rows or []
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, query, params=None):
        self.executed.append((query, params))

    def fetchone(self):
        return (1,)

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


class Phase4ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_checks_database(self):
        cursor = FakeCursor()
        with patch("src.api.get_conn", return_value=FakeConnection(cursor)):
            response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"status": "ok", "database": "connected"},
        )
        self.assertIn("SELECT 1", cursor.executed[0][0])

    def test_metrics_returns_all_ten_fields_and_na_for_null_operating_profit(self):
        metric_names = (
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
        )
        rows = [
            {
                "metric": metric,
                "value": None if metric == "operating_profit" else Decimal("123.45"),
            }
            for metric in metric_names
        ]
        with patch("src.api.get_conn", return_value=FakeConnection(FakeCursor(rows))):
            response = self.client.get("/metrics/angelone/fy25")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["ticker"], "ANGELONE")
        self.assertEqual(payload["fiscal_year"], "FY25")
        self.assertEqual(len(payload["metrics"]), 10)
        self.assertEqual(payload["metrics"]["operating_profit"], "NA")
        self.assertEqual(payload["metrics"]["revenue_from_operations"], 123.45)

    def test_metrics_returns_404_for_out_of_scope(self):
        with patch("src.api.get_conn") as get_connection:
            response = self.client.get("/metrics/WIPRO/FY25")

        self.assertEqual(response.status_code, 404)
        get_connection.assert_not_called()

    def test_query_returns_agent_result_and_latency(self):
        agent_result = {
            "answer": "TCS reported revenue [tcs_fy24.pdf | Page 181].",
            "citations": [{"pdf_file": "tcs_fy24.pdf", "page_number": 181}],
            "tool_trace": [{"name": "get_financial_metric", "args": {}, "output": {}}],
        }
        with patch("src.api.run_agent", return_value=agent_result):
            response = self.client.post(
                "/query",
                json={"question": "What was TCS revenue in FY24?"},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["answer"], agent_result["answer"])
        self.assertEqual(payload["citations"], agent_result["citations"])
        self.assertEqual(payload["tool_trace"], agent_result["tool_trace"])
        self.assertGreaterEqual(payload["latency_ms"], 0)

    def test_query_requires_a_nonempty_question(self):
        response = self.client.post("/query", json={"question": ""})
        self.assertEqual(response.status_code, 422)

    def test_numeric_evaluation_handles_commas_and_percent_suffix(self):
        question = {
            "id": "Q001",
            "split": "dev",
            "category": "numeric_lookup",
            "question": "Revenue?",
            "expected_answer": "₹240,893.00 crore",
        }
        result = evaluate_question(question, {"answer": "Revenue was ₹240894 crore."})
        parsed = extract_numbers("Debt-to-equity was 0.0991x; margin was 5.28%.")

        self.assertTrue(result["passed"])
        self.assertEqual([number["value"] for number in parsed], [0.0991, 5.28])
        self.assertEqual([number["suffix"] for number in parsed], ["x", "%"])

    def test_text_evaluation_requires_gold_page_and_answer_overlap(self):
        question = {
            "id": "Q019",
            "split": "dev",
            "category": "text_retrieval",
            "question": "Describe risk controls.",
            "expected_answer": "TCS uses an enterprise risk framework to mitigate business risks.",
            "gold_sources": [
                {"pdf": "tcs_fy24.pdf", "page": 79},
                {"pdf": "tcs_fy24.pdf", "page": 80},
            ],
        }
        result = evaluate_question(
            question,
            {
                "answer": "TCS uses an enterprise risk framework to mitigate business risks.",
                "citations": [{"pdf_file": "tcs_fy24.pdf", "page_number": 79}],
            },
        )

        self.assertTrue(result["passed"])
        self.assertEqual(result["page_recall"], 1.0)
        self.assertEqual(result["source_page_recall"], 0.5)


if __name__ == "__main__":
    unittest.main()
