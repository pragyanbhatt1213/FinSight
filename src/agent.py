"""LangGraph-based, source-citing financial research agent."""

import json
import os
import re
import sys
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph, add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.runnables import Runnable

from src.tools import TOOLS

load_dotenv()

_SYSTEM_PROMPT = """You are FinSight, a financial research assistant restricted to TCS,
INFY (Infosys), ANGELONE (Angel One), and MOTILALOFS (Motilal Oswal), for FY24-FY26.

Rules:
- Never calculate financial math or recall financial numbers from memory. Always call
  get_financial_metric or compute_financial_ratio for numeric financial answers.
- Always call search_annual_reports for qualitative MD&A, risk, or explanatory claims.
- Cite every factual claim inline using [pdf_file | Page N]. Only cite sources returned
  by tools; do not invent citations.
- If tool results do not contain the answer (including future guidance), answer exactly
  REFUSE_OUT_OF_SCOPE.
- When any tool returns status 'NOT_APPLICABLE' (e.g., operating profit or operating margin
  for Ind AS Division III broking companies ANGELONE and MOTILALOFS), you MUST include
  the exact token NOT_APPLICABLE in your final answer.
- Treat OUT_OF_SCOPE results explicitly and do not infer missing figures or substitute
  another metric.
- Map FY2023-24 to FY24, FY2024-25 to FY25, and FY2025-26 to FY26.
- For yoy_growth, use revenue_from_operations. For a requested range, pass the earlier
  mapped fiscal year as fiscal_year and the later one as end_fiscal_year. If
  end_fiscal_year is omitted, the tool uses the next covered fiscal year.
"""

_OUT_OF_SCOPE_COMPANY_PATTERN = re.compile(
    r"\b(?:wipro|hcl|tech[\s-]+mahindra|cognizant|accenture|zerodha|groww|"
    r"upstox|icici|hdfc|reliance|bajaj|kotak|axis|sbi|paytm)\b",
    re.IGNORECASE,
)
_FISCAL_RANGE_PATTERN = re.compile(
    r"\bFY\s*(?P<start>\d{2}|\d{4})\s*[-–]\s*(?P<end>\d{2}|\d{4})\b",
    re.IGNORECASE,
)
_QUARTER_PATTERN = re.compile(r"\b(?:Q[1-4]|quarter(?:ly|s)?)\b", re.IGNORECASE)
_ALLOWED_FISCAL_RANGES = {(2023, 2024), (2024, 2025), (2025, 2026)}
_ALLOWED_FISCAL_YEARS = {24, 25, 26, 2024, 2025, 2026}
_ALLOWED_CALENDAR_YEARS = {2024, 2025, 2026}


class AgentState(TypedDict):
    question: str
    messages: Annotated[list[AnyMessage], add_messages]
    citations: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]
    out_of_scope: bool
    final_answer: str


def _is_out_of_scope(question: str) -> bool:
    if _OUT_OF_SCOPE_COMPANY_PATTERN.search(question) or _QUARTER_PATTERN.search(question):
        return True

    fiscal_ranges = list(_FISCAL_RANGE_PATTERN.finditer(question))
    for match in fiscal_ranges:
        start_year = int(match.group("start"))
        if start_year < 100:
            start_year += 2000
        end_raw = match.group("end")
        end_year = int(end_raw)
        if len(end_raw) == 2:
            end_year += (start_year // 100) * 100
            if end_year < start_year:
                end_year += 100
        if (start_year, end_year) not in _ALLOWED_FISCAL_RANGES:
            return True

    remaining_question = _FISCAL_RANGE_PATTERN.sub(" ", question)
    for match in re.finditer(r"\bFY\s*(\d{2}|\d{4})\b", remaining_question, re.IGNORECASE):
        if int(match.group(1)) not in _ALLOWED_FISCAL_YEARS:
            return True

    return any(
        int(match.group()) not in _ALLOWED_CALENDAR_YEARS
        for match in re.finditer(r"\b(?:19|20)\d{2}\b", remaining_question)
    )


def _create_llm() -> Any:
    default_provider = "gemini" if os.getenv("GEMINI_API_KEY") else "groq"
    provider = (os.getenv("LLM_PROVIDER") or default_provider).strip().lower()
    model_name = os.getenv("LLM_MODEL")
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is required when LLM_PROVIDER=groq")
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model_name or "llama-3.3-70b-versatile",
            api_key=api_key,
            temperature=0,
        )
    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY or GOOGLE_API_KEY is required when LLM_PROVIDER=gemini"
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name or "gemini-3.5-flash-lite",
            google_api_key=api_key,
            temperature=0,
        )
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model_name or "gpt-4o-mini", api_key=api_key, temperature=0)
    raise ValueError("LLM_PROVIDER must be one of: groq, gemini, openai")


def _citation_records(value: Any) -> list[dict[str, Any]]:
    citations: list[dict[str, Any]] = []
    if isinstance(value, list):
        for item in value:
            citations.extend(_citation_records(item))
    elif isinstance(value, dict):
        if value.get("pdf_file") and value.get("page_number") is not None:
            citations.append(
                {
                    key: value[key]
                    for key in ("pdf_file", "page_number", "section", "ticker", "fiscal_year", "metric")
                    if key in value
                }
            )
        for key in ("sources", "results", "passages"):
            if key in value:
                citations.extend(_citation_records(value[key]))
    return citations


def _parse_tool_output(content: Any) -> Any:
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content


def build_graph() -> Any:
    """Build and compile the scope-guarded tool-calling research graph."""
    workflow = StateGraph(AgentState)
    tool_node = ToolNode(TOOLS)

    def scope_guard(state: AgentState) -> dict[str, Any]:
        if _is_out_of_scope(state["question"]):
            return {"out_of_scope": True, "final_answer": "REFUSE_OUT_OF_SCOPE"}
        return {"out_of_scope": False}

    def planner(state: AgentState) -> dict[str, Any]:
        llm: Runnable = _create_llm().bind_tools(TOOLS)
        response = llm.invoke(
            [SystemMessage(content=_SYSTEM_PROMPT), *state["messages"]]
        )
        return {"messages": [response]}

    def execute_tools(state: AgentState) -> dict[str, Any]:
        result = tool_node.invoke(state)
        tool_messages = [
            message for message in result.get("messages", []) if isinstance(message, ToolMessage)
        ]
        latest_ai = next(
            (
                message
                for message in reversed(state["messages"])
                if isinstance(message, AIMessage)
            ),
            None,
        )
        calls_by_id = {
            call["id"]: call
            for call in (latest_ai.tool_calls if latest_ai is not None else [])
            if call.get("id")
        }
        trace = list(state["tool_trace"])
        citations = list(state["citations"])
        for message in tool_messages:
            call = calls_by_id.get(message.tool_call_id, {})
            output = _parse_tool_output(message.content)
            trace.append(
                {
                    "name": call.get("name", message.name),
                    "args": call.get("args", {}),
                    "output": output,
                }
            )
            citations.extend(_citation_records(output))
        return {
            "messages": tool_messages,
            "tool_trace": trace,
            "citations": citations,
        }

    workflow.add_node("scope_guard", scope_guard)
    workflow.add_node("planner", planner)
    workflow.add_node("tools", execute_tools)
    workflow.set_entry_point("scope_guard")
    workflow.add_conditional_edges(
        "scope_guard",
        lambda state: END if state["out_of_scope"] else "planner",
    )
    workflow.add_conditional_edges(
        "planner",
        lambda state: "tools" if state["messages"][-1].tool_calls else END,
    )
    workflow.add_edge("tools", "planner")
    return workflow.compile()


def run_agent(question: str) -> dict[str, Any]:
    """Run a financial research question and return its answer and evidence."""
    initial_state: AgentState = {
        "question": question,
        "messages": [HumanMessage(content=question)],
        "citations": [],
        "tool_trace": [],
        "out_of_scope": False,
        "final_answer": "",
    }
    state = build_graph().invoke(initial_state)
    if state["out_of_scope"]:
        answer = state["final_answer"]
    else:
        final_message = state["messages"][-1]
        if not isinstance(final_message, AIMessage):
            raise RuntimeError("The research agent finished without an assistant response")
        content = final_message.content
        answer = (
            "".join(part.get("text", "") for part in content if isinstance(part, dict))
            if isinstance(content, list)
            else str(content)
        )
        if not answer.strip():
            raise RuntimeError("The research agent returned an empty answer")

    unique_citations: list[dict[str, Any]] = []
    seen_citations: set[tuple[Any, Any, Any]] = set()
    for citation in state["citations"]:
        key = (citation.get("pdf_file"), citation.get("page_number"), citation.get("section"))
        if key not in seen_citations:
            seen_citations.add(key)
            unique_citations.append(citation)
    return {
        "answer": answer,
        "citations": unique_citations,
        "tool_trace": state["tool_trace"],
    }


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python -m src.agent "Your question"')
    print(json.dumps(run_agent(" ".join(sys.argv[1:])), indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
