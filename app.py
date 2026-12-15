"""Streamlit UI: upload CSV -> plan -> human approval -> SQL/Python/report -> charts + trace."""
import json
import os
import tempfile
import time

import streamlit as st

# Must be the first Streamlit command
st.set_page_config(
    page_title="Agentic AI Data Analyst",
    layout="wide"
)

# Load API key from Streamlit Secrets or environment variable
configured_key = st.secrets.get(
    "GROQ_API_KEY",
    os.environ.get("GROQ_API_KEY", "")
)

if configured_key:
    os.environ["GROQ_API_KEY"] = configured_key

import graph
import tools


# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------

st.title("Agentic AI Data Analyst")

st.caption(
    "Supervisor → SQL Analyst → Python Analyst → Report Analyst "
    "(LangGraph + Groq)"
)


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

with st.sidebar:

    st.header("Settings")

    if configured_key:
        api_key = configured_key
        st.success("Groq API key configured securely.")
    else:
        api_key = st.text_input(
            "Enter Groq API Key",
            type="password",
            help="Your API key is used only by the server."
        )

        if api_key:
            os.environ["GROQ_API_KEY"] = api_key

    model = st.text_input(
        "Model",
        value=graph.MODEL
    )

    # Rebuild LLM only when configuration changes
    current_config = (api_key, model)

    if st.session_state.get("_graph_config") != current_config:
        graph.MODEL = model
        graph._llm = None
        st.session_state["_graph_config"] = current_config

    if not api_key:
        st.warning("Enter your Groq API key to start analysis.")


# --------------------------------------------------
# SESSION STORAGE
# --------------------------------------------------

if "work" not in st.session_state:
    st.session_state.work = tempfile.mkdtemp(
        prefix="analyst_"
    )

work = st.session_state.work

db_path = os.path.join(work, "data.db")


# --------------------------------------------------
# CSV UPLOAD
# --------------------------------------------------

st.subheader("Upload Dataset")

file = st.file_uploader(
    "Upload a CSV dataset",
    type=["csv"]
)

if file is not None:

    if st.session_state.get("loaded") != file.name:

        with st.spinner("Loading dataset..."):

            st.session_state.schema = tools.load_csv(
                file,
                db_path
            )

        st.session_state.loaded = file.name

        for key in ("plan_state", "result"):
            st.session_state.pop(key, None)


if file is None:
    st.info("Upload a CSV file to begin.")
    st.stop()


# --------------------------------------------------
# DATASET SCHEMA
# --------------------------------------------------

with st.expander("Dataset Schema"):

    st.text(
        st.session_state.schema
    )


# --------------------------------------------------
# BUSINESS QUESTION
# --------------------------------------------------

st.subheader("Ask a Business Question")

question = st.text_input(
    "Business Question",
    placeholder="Why did sales decrease in November?"
)


# --------------------------------------------------
# STEP 1: CREATE ANALYSIS PLAN
# --------------------------------------------------

if st.button(
    "1. Create Analysis Plan",
    disabled=not question or not api_key
):

    run_id = time.strftime("%H%M%S")

    out_dir = os.path.join(
        work,
        f"out_{run_id}"
    )

    trace = os.path.join(
        work,
        f"trace_{run_id}.jsonl"
    )

    try:
        with st.spinner("Supervisor Agent is planning..."):

            st.session_state.plan_state = graph.make_plan(
                question,
                db_path,
                out_dir,
                trace
            )

        st.session_state.pop("result", None)
    except Exception as e:  # noqa: BLE001
        st.error(f"Planning stopped: {e}")


# --------------------------------------------------
# STEP 2: REVIEW AND APPROVE PLAN
# --------------------------------------------------

ps = st.session_state.get("plan_state")

if ps:

    st.subheader("Analysis Plan")

    st.caption(
        "Review and edit the plan before executing the agents."
    )

    tasks = st.text_area(
        "SQL Tasks (one per line)",
        value="\n".join(
            ps["plan"]["sql_tasks"]
        )
    )

    py_task = st.text_input(
        "Python Analysis Task",
        value=ps["plan"].get("python_task", "")
    )

    if st.button(
        "2. Approve and Run",
        disabled=not api_key
    ):

        approved = {
            **ps,
            "plan": {
                "sql_tasks": [
                    task
                    for task in tasks.splitlines()
                    if task.strip()
                ],
                "python_task": py_task
            }
        }

        try:
            with st.spinner("AI Agents are working..."):

                st.session_state.result = graph.run_analysis(
                    approved
                )
        except Exception as e:  # noqa: BLE001
            st.error(f"Analysis stopped: {e}")


# --------------------------------------------------
# STEP 3: DISPLAY RESULTS
# --------------------------------------------------

res = st.session_state.get("result")

if res:

    st.subheader("Analysis Report")

    st.markdown(
        res["report"]
    )

    # Warnings
    if res["warnings"]:

        st.warning(
            "Numbers in the report not found in the evidence "
            "(verify manually): "
            + ", ".join(res["warnings"])
        )

    # Charts
    if res["charts"]:

        st.subheader("Generated Charts")

        for chart in res["charts"]:
            st.image(chart)

    # SQL Execution Details
    with st.expander("SQL Executed"):

        for i, result in enumerate(
            res["sql_results"],
            1
        ):

            st.markdown(
                f"**Q{i}: {result['task']}** "
                f"(Attempts: {result['attempts']})"
            )

            st.code(
                result["query"],
                language="sql"
            )

            st.text(
                result["output"]
            )

    # Python Analysis
    with st.expander("Python Analysis"):

        st.code(
            res.get("last_code", ""),
            language="python"
        )

        st.text(
            res.get("python_output", "")
        )

    # Execution Trace
    with st.expander("Execution Trace"):

        with open(
            res["log_path"],
            "r",
            encoding="utf-8"
        ) as trace_file:

            for line in trace_file:

                if line.strip():

                    st.json(
                        json.loads(line),
                        expanded=False
                    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Built with Python, LangGraph, Groq, SQLite and Streamlit."
)
