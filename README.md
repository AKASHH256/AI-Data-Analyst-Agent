# 🤖 AI Data Analyst Agent

### Turning Business Questions into Data-Driven Decisions with Agentic AI

An AI-powered Data Analyst Agent that automates the data analysis workflow using a multi-agent architecture. Instead of manually writing SQL queries, performing calculations, and interpreting results, users can upload a CSV dataset and ask business questions in natural language.

Powered by **LangGraph, Groq LLMs, Python, SQL, and Streamlit**, the system coordinates specialized AI agents to plan investigations, retrieve relevant data, perform statistical analysis, and generate structured business reports with supporting evidence.

---

## 🚀 Key Features

- **Natural Language Business Queries:** Ask questions about your dataset using everyday language without manually writing SQL.
- **Multi-Agent Architecture:** Specialized Supervisor, SQL Analyst, Python Analyst, and Report Analyst agents collaborate to complete the analysis workflow.
- **AI-Generated Analysis Plans:** Automatically converts business questions into structured SQL and Python analysis tasks.
- **Human-in-the-Loop Approval:** Review and modify the proposed analysis plan before execution.
- **Automated SQL Analysis:** Generates and executes read-only SQL queries against uploaded datasets using SQLite.
- **Python-Based Statistical Analysis:** Performs data analysis, calculations, and visualization using Pandas, NumPy, and Matplotlib.
- **Automated Business Reporting:** Converts analytical results into structured reports containing answers, supporting evidence, and caveats.
- **Dynamic Visualizations:** Generates charts based on the analytical requirements.
- **Execution Transparency:** Provides SQL queries, Python execution details, retry information, and agent execution traces.

## 🧠 Multi-Agent Architecture

The application uses LangGraph to orchestrate specialized agents through a structured workflow.

**1. Supervisor Agent**
- Understands the user's business question.
- Inspects the dataset schema.
- Creates a structured analysis plan.

**2. SQL Analyst Agent**
- Converts analysis tasks into SQL queries.
- Executes read-only queries using SQLite.
- Detects query errors and suspicious results.
- Attempts to correct failed queries through a limited retry mechanism.

**3. Python Analyst Agent**
- Performs statistical calculations and deeper analysis.
- Uses Pandas and NumPy for data manipulation.
- Generates visualizations using Matplotlib.

**4. Report Analyst Agent**
- Combines SQL results and Python analysis.
- Generates structured business insights.
- Uses supporting evidence to explain findings.
- Highlights analytical limitations and caveats.

### Workflow

CSV Upload → Schema Inspection → Supervisor Planning → Human Approval → SQL Analysis → Python Analysis → Business Report & Visualizations

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangGraph | Multi-agent workflow orchestration |
| Groq LLM | AI-powered reasoning and analysis |
| LangChain | LLM integration
