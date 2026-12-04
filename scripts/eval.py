"""Run the FinSight benchmark and write detailed per-question results."""

import argparse
import json
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
QUESTIONS_PATH = ROOT / "data" / "eval_questions.json"
DEFAULT_OUTPUT_PATH = ROOT / "data" / "eval_results.json"
CATEGORIES = (
    "numeric_lookup",
    "ratio_computation",
    "text_retrieval",
    "multi_hop_compare",
    "unanswerable",
)
_NUMBER_PATTERN = re.compile(
    r"(?<![\w.])"
    r"(?P<number>[-+]?(?:\d{1,2}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?)\s*(?P<suffix>[%xX])?(?![\w,])"
)
_WORD_PATTERN = re.compile(r"\b[a-z][a-z'-]{2,}\b", re.IGNORECASE)
_STOP_WORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "could",
    "for",
    "from",
    "has",
    "have",
    "how",
    "in",
    "into",
    "is",
    "it",
    "its",
    "may",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "through",
    "to",
    "was",
    "were",
    "what",
    "when",
    "which",
    "who",
    "with",
}


def extract_numbers(text: str) -> list[dict[str, Any]]:
    """Return parsed numeric values and their optional percent/multiple suffixes."""
    numbers: list[dict[str, Any]] = []
    for match in _NUMBER_PATTERN.finditer(text):
        raw_number = match.group("number")
        try:
            value = float(raw_number.replace(",", ""))
        except ValueError:
            continue
        numbers.append({"value": value, "text": raw_number, "suffix": match.group("suffix")})
    return numbers


def _within_numeric_tolerance(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= 0.05 or abs(actual - expected) <= abs(expected) * 0.005


def _fact_words(text: str) -> set[str]:
    return {
        word.lower()
        for word in _WORD_PATTERN.findall(text)
        if word.lower() not in _STOP_WORDS
    }


def _matching_pages(citations: list[dict[str, Any]], gold_sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cited_pages = {
        (citation.get("pdf_file", citation.get("pdf")), citation.get("page_number", citation.get("page")))
        for citation in citations
        if isinstance(citation, dict)
    }
    return [
        {"pdf": source.get("pdf"), "page": source.get("page")}
        for source in gold_sources
        if (source.get("pdf"), source.get("page")) in cited_pages
    ]


def evaluate_question(question: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Score one agent response and retain the component checks for the log."""
    answer = str(result.get("answer", ""))
    category = question["category"]
    expected_answer = str(question.get("expected_answer", ""))
    citations = result.get("citations", [])
    if not isinstance(citations, list):
        citations = []

    record: dict[str, Any] = {
        "id": question["id"],
        "split": question["split"],
        "category": category,
        "question": question["question"],
        "expected_answer": expected_answer,
        "answer": answer,
        "latency_ms": result.get("latency_ms"),
        "citations": citations,
        "tool_trace": result.get("tool_trace", []),
    }

    if category == "unanswerable":
        record["passed"] = "REFUSE_OUT_OF_SCOPE" in answer
        record["refused"] = "REFUSE_OUT_OF_SCOPE" in answer
        return record

    if category in {"numeric_lookup", "ratio_computation"}:
        if expected_answer == "NOT_APPLICABLE":
            record["passed"] = "NOT_APPLICABLE" in answer
            record["expected_values"] = []
            record["matched_values"] = []
            return record

        expected_numbers = extract_numbers(expected_answer)
        answer_numbers = extract_numbers(answer)
        matches = [
            {"expected": expected["value"], "actual": actual["value"]}
            for expected in expected_numbers
            for actual in answer_numbers
            if _within_numeric_tolerance(actual["value"], expected["value"])
        ]
        record["expected_values"] = expected_numbers
        record["answer_values"] = answer_numbers
        record["matched_values"] = matches
        record["passed"] = bool(matches)
        return record

    if category in {"text_retrieval", "multi_hop_compare"}:
        gold_sources = question.get("gold_sources", [])
        matched_pages = _matching_pages(citations, gold_sources)
        expected_facts = _fact_words(expected_answer)
        answer_facts = _fact_words(answer)
        matched_facts = sorted(expected_facts & answer_facts)
        fact_recall = len(matched_facts) / len(expected_facts) if expected_facts else 0.0
        expected_numbers = extract_numbers(expected_answer)
        answer_numbers = extract_numbers(answer)
        matched_numbers = [
            {"expected": expected["value"], "actual": actual["value"]}
            for expected in expected_numbers
            for actual in answer_numbers
            if _within_numeric_tolerance(actual["value"], expected["value"])
        ]
        page_recall = 1.0 if matched_pages else 0.0
        source_page_recall = len(matched_pages) / len(gold_sources) if gold_sources else 0.0
        has_answer_overlap = fact_recall >= 0.15 or bool(matched_numbers)
        has_page_match = bool(matched_pages)
        record.update(
            {
                "gold_page_count": len(gold_sources),
                "matched_pages": matched_pages,
                "page_recall": page_recall,
                "source_page_recall": source_page_recall,
                "expected_facts": sorted(expected_facts),
                "matched_facts": matched_facts,
                "fact_recall": fact_recall,
                "expected_values": expected_numbers,
                "matched_values": matched_numbers,
                "has_answer_overlap": has_answer_overlap,
                "passed": has_page_match and has_answer_overlap,
            }
        )
        return record

    record["passed"] = False
    record["error"] = f"Unsupported benchmark category: {category}"
    return record


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(bool(record.get("passed")) for record in records)
    answered = [
        record for record in records
        if isinstance(record.get("answer"), str)
    ]
    refused = sum("REFUSE_OUT_OF_SCOPE" in record.get("answer", "") for record in answered)
    page_records = [record for record in records if record.get("gold_page_count", 0)]
    page_hits = sum(bool(record.get("matched_pages")) for record in page_records)
    source_count = sum(record.get("gold_page_count", 0) for record in page_records)
    matched_source_count = sum(len(record.get("matched_pages", [])) for record in page_records)
    latencies = [
        float(record["latency_ms"])
        for record in records
        if isinstance(record.get("latency_ms"), (int, float))
    ]
    return {
        "total": len(records),
        "passed": passed,
        "accuracy": passed / len(records) if records else 0.0,
        "refusal_rate": refused / len(records) if records else 0.0,
        "page_recall": page_hits / len(page_records) if page_records else None,
        "source_page_recall": matched_source_count / source_count if source_count else None,
        "questions_with_page_match": page_hits,
        "questions_with_gold_pages": len(page_records),
        "matched_gold_pages": matched_source_count,
        "gold_pages": source_count,
        "p50_latency_ms": _percentile(latencies, 0.50),
        "p95_latency_ms": _percentile(latencies, 0.95),
    }


def _print_summary(records: list[dict[str, Any]]) -> None:
    print(f"{'Split':<8} {'Category':<22} {'Passed':>8} {'Total':>7} {'Accuracy':>10} {'Page recall':>12}")
    print("-" * 72)
    for split in ("dev", "test"):
        for category in CATEGORIES:
            group = [
                record for record in records
                if record["split"] == split and record["category"] == category
            ]
            if not group:
                continue
            summary = _summary(group)
            page_recall = summary["page_recall"]
            page_text = f"{page_recall:.1%}" if page_recall is not None else "N/A"
            print(
                f"{split:<8} {category:<22} {summary['passed']:>8} "
                f"{summary['total']:>7} {summary['accuracy']:>9.1%} {page_text:>12}"
            )
    overall = _summary(records)
    print("-" * 72)
    print(
        f"Overall accuracy: {overall['passed']}/{overall['total']} "
        f"({overall['accuracy']:.1%}) | Refusal rate: {overall['refusal_rate']:.1%} "
        f"| Page recall: "
        f"{overall['page_recall']:.1%}" if overall["page_recall"] is not None else
        f"Overall accuracy: {overall['passed']}/{overall['total']} "
        f"({overall['accuracy']:.1%}) | Refusal rate: {overall['refusal_rate']:.1%} "
        "| Page recall: N/A",
    )
    p50 = overall["p50_latency_ms"]
    p95 = overall["p95_latency_ms"]
    print(f"P50 latency: {p50:.1f} ms | P95 latency: {p95:.1f} ms" if p50 is not None else "P50/P95 latency: N/A")


def run_evaluation(split: str, delay: float, output_path: Path) -> dict[str, Any]:
    """Run the selected benchmark split, persist results, and print a summary."""
    if delay < 0:
        raise ValueError("--delay must be zero or greater")

    from src.agent import run_agent

    payload = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    questions = payload["questions"]
    if split != "all":
        questions = [question for question in questions if question["split"] == split]

    records: list[dict[str, Any]] = []
    for index, question in enumerate(questions):
        started = time.perf_counter()
        try:
            agent_result = run_agent(question["question"])
            elapsed_ms = (time.perf_counter() - started) * 1000
            agent_result = dict(agent_result)
            agent_result["latency_ms"] = elapsed_ms
            record = evaluate_question(question, agent_result)
        except Exception as error:
            elapsed_ms = (time.perf_counter() - started) * 1000
            record = evaluate_question(
                question,
                {
                    "answer": "",
                    "citations": [],
                    "tool_trace": [],
                    "latency_ms": elapsed_ms,
                },
            )
            record["error"] = f"{type(error).__name__}: {error}"
            record["traceback"] = traceback.format_exc()
        records.append(record)
        print(
            f"[{index + 1}/{len(questions)}] {question['id']} "
            f"{'PASS' if record['passed'] else 'FAIL'} "
            f"({elapsed_ms:.1f} ms)"
        )
        if delay and index + 1 < len(questions):
            time.sleep(delay)

    document = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "summary": {
            "overall": _summary(records),
            "by_split": {
                name: _summary([record for record in records if record["split"] == name])
                for name in ("dev", "test")
            },
            "by_category": {
                category: _summary([record for record in records if record["category"] == category])
                for category in CATEGORIES
            },
        },
        "results": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _print_summary(records)
    print(f"Detailed results written to {output_path}")
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between questions")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path for the detailed JSON results",
    )
    args = parser.parse_args()
    run_evaluation(args.split, args.delay, args.out)


if __name__ == "__main__":
    main()
