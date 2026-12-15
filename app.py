"""Streamlit UI: upload CSV -> plan -> human approval -> SQL/Python/report -> charts + trace."""
import json
import os
import tempfile
import time

import streamlit as st

import graph
import tools

import streamlit as st

api_key = st.text_input(
    "Enter Groq API Key",
    type="password"
)

st.set_page_config(page_title="Agentic AI Data Analyst", layout="wide")
st.title("Agentic AI Data Analyst")
st.caption("Supervisor -> SQL Analyst -> Python Analyst -> Report Analyst (LangGraph + Groq)")

with st.sidebar:
    key = st.text_input("Groq API key", type="password", value=os.environ.get("GROQ_API_KEY", ""))
    if key:
        os.environ["GROQ_API_KEY"] = key
    graph.MODEL = st.text_input("Model", value=graph.MODEL)
    graph._llm = None  # rebuild the client if the key or model changed

if "work" not in st.session_state:
    st.session_state.work = tempfile.mkdtemp(prefix="analyst_")
work = st.session_state.work
db_path = os.path.join(work, "data.db")

file = st.file_uploader("Upload a CSV dataset", type="csv")
if file is not None and st.session_state.get("loaded") != file.name:
    st.session_state.schema = tools.load_csv(file, db_path)
    st.session_state.loaded = file.name
    for k in ("plan_state", "result"):
        st.session_state.pop(k, None)

if file is None:
    st.info("Upload a CSV to begin.")
    st.stop()

with st.expander("Dataset schema"):
    st.text(st.session_state.schema)

question = st.text_input("Business question", placeholder="Why did sales decrease in November?")

if st.button("1. Create analysis plan", disabled=not question):
    run_id = time.strftime("%H%M%S")
    out_dir = os.path.join(work, f"out_{run_id}")
    trace = os.path.join(work, f"trace_{run_id}.jsonl")
    with st.spinner("Supervisor is planning..."):
        st.session_state.plan_state = graph.make_plan(question, db_path, out_dir, trace)
    st.session_state.pop("result", None)

ps = st.session_state.get("plan_state")
if ps:
    st.subheader("Plan (review and edit before anything runs)")
    tasks = st.text_area("SQL tasks, one per line", "\n".join(ps["plan"]["sql_tasks"]))
    py_task = st.text_input("Python task", ps["plan"].get("python_task", ""))
    if st.button("2. Approve and run"):
        approved = {**ps, "plan": {"sql_tasks": [t for t in tasks.splitlines() if t.strip()],
                                   "python_task": py_task}}
        with st.spinner("Agents are working..."):
            st.session_state.result = graph.run_analysis(approved)

res = st.session_state.get("result")
if res:
    st.subheader("Report")
    st.markdown(res["report"])
    if res["warnings"]:
        st.warning("Numbers in the report not found in the evidence (verify manually): "
                   + ", ".join(res["warnings"]))
    for c in res["charts"]:
        st.image(c)
    with st.expander("SQL executed"):
        for i, r in enumerate(res["sql_results"], 1):
            st.markdown(f"**Q{i}: {r['task']}** (attempts: {r['attempts']})")
            st.code(r["query"], language="sql")
            st.text(r["output"])
    with st.expander("Python analysis"):
        st.code(res.get("last_code", ""), language="python")
        st.text(res.get("python_output", ""))
    with st.expander("Execution trace"):
        with open(res["log_path"]) as f:
            for line in f:
                st.json(json.loads(line), expanded=False)
