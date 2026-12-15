"""Multi-agent analyst workflow built with LangGraph.

plan graph:      schema -> supervisor                      (then a human approves)
analysis graph:  sql_analyst (retry loop) -> python_analyst (retry loop) -> report_analyst
"""
import glob
import json
import os
import re
import sys
import tempfile
import time
from typing import TypedDict

from langgraph.graph import END, StateGraph

from dotenv import load_dotenv
load_dotenv(override=True)


import tools

MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_RETRIES = 2  # "limited query correction": at most 2 fix attempts per step


class State(TypedDict, total=False):
    question: str
    db_path: str
    out_dir: str
    log_path: str
    schema: str
    plan: dict
    sql_idx: int
    sql_retries: int
    sql_error: str
    last_sql: str
    sql_results: list
    py_retries: int
    py_error: str
    last_code: str
    python_output: str
    charts: list
    report: str
    warnings: list


# ---------------------------------------------------------------- LLM + logging
_llm = None
MAX_LLM_TRIES = 5


def _retry_wait(err, attempt: int) -> float:
    """Seconds to wait after a 429: use Groq's retry-after header or message, else back off."""
    try:
        return min(float(err.response.headers["retry-after"]) + 1, 65)
    except Exception:  # noqa: BLE001
        pass
    m = re.search(r"try again in (?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?", str(err))
    if m and (m.group(1) or m.group(2)):
        return min(int(m.group(1) or 0) * 60 + float(m.group(2) or 0) + 1, 65)
    return min(5 * attempt, 30)


def ask(role: str, system: str, user: str) -> str:
    """One LLM call. `role` is only used for logging (and by tests)."""
    global _llm
    if _llm is None:
        from langchain_groq import ChatGroq

        _llm = ChatGroq(model=MODEL, temperature=0, max_retries=0)  # retries handled below
    for attempt in range(1, MAX_LLM_TRIES + 1):
        try:
            return _llm.invoke([("system", system), ("human", user)]).content
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ != "RateLimitError":
                raise
            if "per day" in str(e).lower():
                raise RuntimeError(
                    "Groq daily token limit reached. Try again later or use another model."
                ) from e
            if attempt == MAX_LLM_TRIES:
                raise RuntimeError(
                    "Groq per-minute token limit still hit after several waits. "
                    "Wait a minute and try again."
                ) from e
            wait = _retry_wait(e, attempt)
            print(f"[rate limit] {role}: waiting {wait:.0f}s (try {attempt}/{MAX_LLM_TRIES})")
            time.sleep(wait)


def log(state: State, agent: str, event: str, **data):
    entry = {"t": round(time.time(), 2), "agent": agent, "event": event, **data}
    path = state.get("log_path")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(entry) + "\n")


def strip_fences(text: str) -> str:
    m = re.search(r"```(?:\w+)?\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


def parse_json(text: str):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------- agents
def schema_node(state: State) -> State:
    schema = tools.get_schema(state["db_path"])
    log(state, "schema", "loaded", schema=schema[:1500])
    return {"schema": schema}


def supervisor(state: State) -> State:
    system = (
        "You are the Supervisor of a data analysis team. Given a business question and "
        "a database schema, write a short analysis plan. Reply with JSON only: "
        '{"sql_tasks": ["<=4 short data-retrieval tasks, in plain English, NOT SQL"], '
        '"python_task": "one statistical calculation or chart to produce"}'
    )
    raw = ask("supervisor", system, f"Schema:\n{state['schema']}\n\nQuestion: {state['question']}")
    plan = parse_json(raw)
    if not plan or not plan.get("sql_tasks"):
        plan = {"sql_tasks": [state["question"]], "python_task": "Summarise the key trend."}
        log(state, "supervisor", "plan_parse_failed_using_fallback", raw=raw[:500])
    plan["sql_tasks"] = [str(t) for t in plan["sql_tasks"]][:4]
    log(state, "supervisor", "plan", plan=plan)
    return {"plan": plan}


def suspicious(output: str) -> str:
    """Detect silent failures: 0 rows, or a column that is entirely NULL/empty."""
    import io

    import pandas as pd

    if output.startswith("(0 rows)"):
        return "The query returned 0 rows."
    lines = [ln for ln in output.splitlines() if not ln.startswith("[showing")]
    try:
        df = pd.read_csv(io.StringIO("\n".join(lines)))
    except Exception:  # noqa: BLE001
        return ""
    empty = [c for c in df.columns if len(df) and df[c].isna().all()]
    return f"Column(s) {empty} are entirely NULL/empty, so an expression probably failed." if empty else ""


def sql_analyst(state: State) -> State:
    idx = state.get("sql_idx", 0)
    task = state["plan"]["sql_tasks"][idx]
    retries = state.get("sql_retries", 0)
    system = (
    "You are a SQL analyst working with SQLite. Write ONE read-only SELECT query. "
    "Use only columns that exist in the schema. Reply with SQL only. "
    "IMPORTANT DATE RULES: order_date is stored in ISO format YYYY-MM-DD. "
    "order_month is already stored in YYYY-MM format. "
    "For monthly grouping, use order_month directly. "
    "For date filtering, compare order_date directly using ISO dates "
    "such as '2016-12-01' and '2017-02-01'. "
    "Never convert dates using substr(), split(), or MM-DD-YYYY assumptions. "
    "Never invent dates or month values. "
    "The table has no order ID: each row is one order line item, so COUNT(*) counts "
    "line items, not orders; name such a column line_items."
)
    user = f"Schema:\n{state['schema']}\n\nTask: {task}"
    if state.get("sql_error"):
        user += (
            f"\n\nYour previous query:\n{state['last_sql']}\nfailed or looked wrong with:\n"
            f"{state['sql_error']}\nFix it."
        )
    sql = strip_fences(ask("sql_analyst", system, user))
    output = tools.run_sql(sql, state["db_path"])
    failed = output.startswith("ERROR")
    if not failed:
        problem = suspicious(output)
        if problem:
            failed, output = True, f"ERROR: suspicious result. {problem}"
    log(state, "sql_analyst", "query", task=task, sql=sql, attempt=retries + 1,
        failed=failed, output=output[:800])
    results = list(state.get("sql_results", []))
    if failed and retries < MAX_RETRIES:
        return {"sql_error": output, "last_sql": sql, "sql_retries": retries + 1}
    results.append({"task": task, "query": sql, "output": output,
                    "failed": failed, "attempts": retries + 1})
    return {"sql_results": results, "sql_idx": idx + 1, "sql_retries": 0,
            "sql_error": "", "last_sql": ""}


def route_sql(state: State) -> str:
    if state.get("sql_error"):
        return "sql_analyst"
    if state.get("sql_idx", 0) < len(state["plan"]["sql_tasks"]):
        return "sql_analyst"
    return "python_analyst"


def python_analyst(state: State) -> State:
    retries = state.get("py_retries", 0)

    evidence = "\n\n".join(
        f"Q{i+1} ({r['task']}):\n{r['output'][:1200]}"
        for i, r in enumerate(state.get("sql_results", []))
    )

    python_task = state["plan"].get("python_task", "")
    task_lower = python_task.lower()

    chart_required = any(
        word in task_lower
        for word in ["chart", "plot", "graph", "visual"]
    )

    chart_path = os.path.join(state["out_dir"], "chart_1.png")
    os.makedirs(state["out_dir"], exist_ok=True)

    # Remove an old chart so a previous run cannot pass validation.
    if os.path.exists(chart_path):
        os.remove(chart_path)

    system = (
        "You are a Python data analyst. Write executable Python code only. "
        "Use pandas, numpy and matplotlib when needed. "
        "IMPORTANT: The helper sql('SELECT ...') is already provided. "
        "Never redefine sql(). Never create a placeholder for sql(). "
        "Use the existing sql() helper to query the SQLite database. "
        "Print every important calculated result. "
        "Use ASCII characters only in print statements and labels. "
        "Do not use Unicode hyphens, special dashes or special symbols. "
    )

    if chart_required:
        system += (
            "A chart is mandatory for this task. "
            "Create one clear matplotlib figure based on the actual database data. "
            "Save it using exactly this statement: "
            "plt.savefig(os.path.join(OUT_DIR, 'chart_1.png'), "
            "dpi=150, bbox_inches='tight'). "
            "Do not use plt.show(). Do not use another filename. "
            "Do not skip saving the chart. "
            "Do not redefine OUT_DIR. "
        )

    system += "Return Python code only, without explanations or Markdown fences."

    user = (
        f"Schema:\n{state['schema']}\n\n"
        f"Business question: {state['question']}\n\n"
        f"Python task: {python_task}\n\n"
        f"SQL evidence:\n{evidence}"
    )

    if state.get("py_error"):
        user += (
            f"\n\nPrevious code:\n{state.get('last_code', '')}\n\n"
            f"Execution error:\n{state['py_error']}\n\n"
            "Fix the error. Return the complete corrected Python code."
        )

    code = strip_fences(ask("python_analyst", system, user))

    output = tools.run_python(
        code,
        state["db_path"],
        state["out_dir"]
    )

    failed = output.startswith("ERROR")

    if chart_required and not os.path.isfile(chart_path):
        failed = True
        output += (
            "\nERROR: Required chart file chart_1.png was not generated. "
            "Create the matplotlib chart and save it to the exact required path."
        )

    log(
        state,
        "python_analyst",
        "run",
        attempt=retries + 1,
        failed=failed,
        code=code[:1500],
        output=output[:1200]
    )

    if failed and retries < MAX_RETRIES:
        return {
            "py_error": output,
            "last_code": code,
            "py_retries": retries + 1
        }

    charts = sorted(
        glob.glob(os.path.join(state["out_dir"], "*.png"))
    )

    return {
        "python_output": output,
        "py_error": "",
        "last_code": code,
        "charts": charts
    }



def route_python(state: State) -> str:
    return "python_analyst" if state.get("py_error") else "report_analyst"


EV_NUM = re.compile(r"-?\d+(?:\.\d+)?")  # evidence: commas are CSV separators
REPORT_NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")  # report: 96,999.04 allowed


def _close(f: float, e: float) -> bool:
    return abs(f - e) <= max(0.001 * abs(e), 0.051)


def ungrounded_numbers(report: str, evidence: str):
    """Heuristic: report numbers that are neither in the evidence nor a simple
    difference / percent change / share computed from two evidence numbers."""
    ev = sorted({abs(float(t)) for t in EV_NUM.findall(evidence)})[:400]
    derived = []
    for i, a in enumerate(ev):
        for b in ev[i + 1:]:
            derived.append(b - a)  # difference
            if a:
                derived.append((b - a) / a * 100)  # percent change
            derived.append(a / b * 100 if b else 0)  # share of total (%)
            derived.append((b - a) / b * 100 if b else 0)  # drop vs the larger value (%)
    bad = []
    for tok in REPORT_NUM.findall(report):
        if "." not in tok and len(tok.replace(",", "")) < 3:
            continue  # skip small integers and list numbering
        f = float(tok.replace(",", ""))
        if not any(_close(f, e) for e in ev) and not any(_close(f, d) for d in derived):
            bad.append(tok)
    return sorted(set(bad))


def report_analyst(state: State) -> State:
    parts = [f"Q{i+1} ({r['task']})\nSQL: {r['query']}\nResult:\n{r['output'][:1500]}"
             for i, r in enumerate(state.get("sql_results", []))]
    parts.append(f"Python analysis output:\n{state.get('python_output', '')}")
    evidence = "\n\n".join(parts)
    system = (
        "You are the Report Analyst. Write a concise business report using ONLY the "
        "evidence given. Every number must appear in the evidence. Structure: "
        "**Answer**, **Evidence** (cite Q1, Q2... or Python), **Caveats**. If the evidence "
        "cannot explain something, say so instead of guessing."
    )
    report = ask("report_analyst", system, f"Question: {state['question']}\n\nEvidence:\n{evidence}")
    warnings = ungrounded_numbers(report, evidence)
    log(state, "report_analyst", "report", report=report, ungrounded_numbers=warnings)
    return {"report": report, "warnings": warnings}


# ---------------------------------------------------------------- graphs
def build_plan_graph():
    g = StateGraph(State)
    g.add_node("schema", schema_node)
    g.add_node("supervisor", supervisor)
    g.set_entry_point("schema")
    g.add_edge("schema", "supervisor")
    g.add_edge("supervisor", END)
    return g.compile()


def build_analysis_graph():
    g = StateGraph(State)
    g.add_node("sql_analyst", sql_analyst)
    g.add_node("python_analyst", python_analyst)
    g.add_node("report_analyst", report_analyst)
    g.set_entry_point("sql_analyst")
    g.add_conditional_edges("sql_analyst", route_sql,
                            {"sql_analyst": "sql_analyst", "python_analyst": "python_analyst"})
    g.add_conditional_edges("python_analyst", route_python,
                            {"python_analyst": "python_analyst", "report_analyst": "report_analyst"})
    g.add_edge("report_analyst", END)
    return g.compile()


def make_plan(question: str, db_path: str, out_dir: str, log_path: str) -> State:
    os.makedirs(out_dir, exist_ok=True)
    state: State = {"question": question, "db_path": db_path, "out_dir": out_dir, "log_path": log_path}
    log(state, "user", "question", question=question)
    return build_plan_graph().invoke(state)


def run_analysis(state: State) -> State:
    fresh = {**state, "sql_idx": 0, "sql_retries": 0, "sql_error": "", "sql_results": [],
             "py_retries": 0, "py_error": "", "charts": []}
    return build_analysis_graph().invoke(fresh, config={"recursion_limit": 60})


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Run the analyst workflow from the terminal.")
    p.add_argument("csv")
    p.add_argument("question")
    p.add_argument("--auto", action="store_true", help="skip the human plan-approval step")
    args = p.parse_args()

    work = tempfile.mkdtemp(prefix="analyst_")
    db, out, trace = os.path.join(work, "data.db"), "outputs", "trace.jsonl"
    open(trace, "w").close()
    tools.load_csv(args.csv, db)
    st = make_plan(args.question, db, out, trace)
    print("\nPLAN:", json.dumps(st["plan"], indent=2))
    if not args.auto and input("\nApprove plan? [y/N] ").strip().lower() != "y":
        sys.exit("Plan rejected; nothing executed.")
    st = run_analysis(st)
    print("\nREPORT\n", st["report"])
    if st["warnings"]:
        print("\nNumbers not found in evidence (check manually):", st["warnings"])
    print("\nCharts:", st["charts"], "\nTrace saved to", trace)
