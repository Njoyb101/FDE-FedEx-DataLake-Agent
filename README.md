# FDE-FedEx-DataLake-Agent

A multi-agent LangGraph application that routes natural-language user queries to specialized ReAct tool-using agents for **web search**, **AWS S3 data lake management**, and **sandboxed data analysis**.

## Project Summary

This project implements a router-orchestrated multi-agent workflow built with **LangGraph** and **LangChain**, powered by **OpenRouter** (`openrouter/free` via `ChatOpenAI`). When a user submits a query, `MainAgentOrchestrator` uses an LLM-based router (`AgentRouter`) to classify the request and dispatch it to one of three specialized sub-agents:

- **Webber Agent (`webber`)**: Searches the web for up-to-date information using Tavily Search and returns concise answers (under 20 words, always tool-backed).
- **Data Lake Dev Agent (`datalake`)**: Manages AWS S3 buckets, folders, and objects through 11 typed tools backed by `boto3` and an `AWSDataLake` abstraction (upload, download, copy, move, delete, list files, create directory, get metadata, check existence, create bucket, list buckets).
- **Insights Analyst Agent (`insightsanalyst`)**: Analyzes local datasets in the `uploads/` directory (includes sample `uploads/products.csv` with 500 product rows) by generating Python code and executing it inside an ephemeral, network-isolated Docker container with read-only mounts.

All three sub-agents inherit from a shared generic base class, `BaseToolAgent[StateT, ToolkitT]` (`agents/base_agent.py`), which encapsulates the ReAct graph loop (`START → llm_node → tool_node ↔ llm_node → END`), state handling, invocation, and Mermaid PNG graph export.

---

## Project Architecture

### Workflow Overview

```mermaid
flowchart TD
    User([User Query]) --> Main["main.py / MainAgentOrchestrator"]
    Main --> Router["AgentRouter (route node)"]

    Router -->|"route = webber"| Webber["WebberAgent"]
    Router -->|"route = datalake"| DataLake["DataLakeDevAgent"]
    Router -->|"route = insightsanalyst"| Analyst["AnalystAgent"]

    subgraph ReAct["Shared BaseToolAgent ReAct Loop"]
        direction LR
        LLM["llm_node"] -->|"tool_calls present"| Tool["tool_node"]
        Tool --> LLM
        LLM -->|"no tool_calls"| SubEnd([Return final message])
    end

    Webber --> Tavily["TavilySearch (utils/web_utils.py)"]
    DataLake --> S3["AWSDataLake / boto3 S3 (utils/awsdatalake.py)"]
    Analyst --> Docker["Docker Sandbox: python:3.13-slim\nuploads/ mounted read-only, --network none"]

    Tavily --> Output([Final Answer + sample_results/main_agent_response.txt])
    S3 --> Output
    Docker --> Output
```

Pre-generated LangGraph diagrams are stored in `images/`:

![Main Agent Orchestrator Graph](images/main_agent_graph.png)

- `images/main_agent_graph.png` — Main router orchestrator graph
- `images/webber_agent_graph.png` — Webber sub-agent graph
- `images/datalake_agent_graph.png` — DataLake sub-agent graph
- `images/analyst_agent_graph.png` — Analyst sub-agent graph

### Sub-Agents & Tools

| Route Key | Agent Class | State Schema | Toolkit & Tools | External Service / Runtime |
| --- | --- | --- | --- | --- |
| `webber` | `WebberAgent` (`agents/webber.py`) | `WebberAgentSchema` | `WebberTools`: `search_tool` | Tavily Search API (`TAVILY_API_KEY`) |
| `datalake` | `DataLakeDevAgent` (`agents/datalake.py`) | `DataLakeDevAgent_Schema` | `DataLakeToolkit`: `upload_file_tool`, `download_file_tool`, `copy_file_tool`, `move_file_tool`, `delete_file_tool`, `list_files_tool`, `create_directory_tool`, `get_file_metadata_tool`, `file_exists_tool`, `create_bucket_tool`, `list_buckets_tool` | AWS S3 via `boto3` (`default` profile, `ap-south-1` default) |
| `insightsanalyst` | `AnalystAgent` (`agents/analyst.py`) | `InsightsAnalystAgent_Schema` | `AnalystToolKit`: `run_python_code` | Local Docker (`python:3.13-slim`, 512 MB RAM, 1.0 CPU, 30s timeout, no network, `:ro` mounts) |

> **Routing fallback:** If the router LLM returns an unrecognized label, `AgentRouter` safely defaults to `Route.WEB` (`webber`).

### Design Highlights

- **Shared `BaseToolAgent` (`agents/base_agent.py`)**: Standardizes LLM tool binding, conditional tool-call routing, graph compilation, execution (`run` / `invoke`), and graph rendering (`save_graph_image`), with override hooks (`_get_tools`, `_execute_tool`, `_build_prompt`).
- **Storage Abstraction (`utils/datalake.py` → `utils/awsdatalake.py`)**: `DataLakeStorage` defines the abstract contract implemented by `AWSDataLake`, including key/prefix normalization, `..` traversal rejection, and optional overwrite protection (`overwrite=False` by default).
- **Sandboxed Code Execution (`tools/analyst.py`)**: Runs agent-generated Python in `docker run --rm --network none --memory 512m --cpus 1.0` with `uploads/` and the temp script mounted read-only, enforcing a 30-second timeout and cleaning up the temp script afterward.
- **Typed Schemas & Graph Enums**: `schemas/agents.py` defines Pydantic state models (`MainAgent_Schema`, `WebberAgentSchema`, `DataLakeDevAgent_Schema`, `InsightsAnalystAgent_Schema`); `utils/graph_utils.py` defines `Node` and `Route` `StrEnum` values.

### Repository Structure

```text
FDE-FedEx-DataLake-Agent/
├── main.py                      # CLI entry point for MainAgentOrchestrator
├── agents/
│   ├── base_agent.py            # Generic BaseToolAgent ReAct LangGraph base class
│   ├── router.py                # AgentRouter, SubAgentNode, MainAgentOrchestrator
│   ├── webber.py                # Web search sub-agent
│   ├── datalake.py              # AWS S3 data lake sub-agent
│   └── analyst.py               # Sandboxed Python data analyst sub-agent
├── tools/
│   ├── webber.py                # WebberTools (Tavily search_tool)
│   ├── datalake.py              # DataLakeToolkit (11 S3 @tool wrappers)
│   └── analyst.py               # AnalystToolKit (Docker-sandboxed run_python_code)
├── schemas/
│   └── agents.py                # Pydantic state schemas for all graphs
├── utils/
│   ├── llm.py                   # OpenRouter ChatOpenAI loader (PickLlm)
│   ├── env_loader.py            # .env loading and API key helpers
│   ├── graph_utils.py           # Node and Route StrEnum constants
│   ├── web_utils.py             # Tavily & DuckDuckGo search helpers
│   ├── datalake.py              # Abstract DataLakeStorage interface
│   └── awsdatalake.py           # boto3 AWS S3 implementation
├── uploads/
│   └── products.csv             # Sample 500-row dataset for AnalystAgent
├── images/                      # Saved Mermaid PNG diagrams of agent graphs
├── sample_results/              # Sample outputs & full graph execution traces
├── pyproject.toml               # uv / PEP 621 project config & dependencies
├── requirements.txt             # pip requirements file
├── uv.lock                      # Locked dependency versions for uv
└── .python-version              # Pinned Python version (3.13)
```

---

## Dependencies

### System Prerequisites

- **Python `>=3.13`** (pinned to `3.13` in `.python-version`)
- **[`uv`](https://docs.astral.sh/uv/)** (recommended) or `pip`
- **Docker Desktop / Docker Engine** — required for `AnalystAgent` (`run_python_code` runs `python:3.13-slim`)
- **AWS credentials** — required for `DataLakeDevAgent` (`AWSDataLake` defaults to AWS CLI profile `default` and region `ap-south-1`)

### Environment Variables

Create a `.env` file in the repository root:

```dotenv
OPENROUTER_API_KEY=your_openrouter_api_key
TAVILY_API_KEY=your_tavily_api_key
```

| Variable | Required By | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | All agents & router (`utils/llm.py`) | Authenticates against `https://openrouter.ai/api/v1` using model `openrouter/free`. Raises `ValueError` at import time if missing. |
| `TAVILY_API_KEY` | `WebberAgent` (`utils/web_utils.py`) | Authenticates Tavily web search queries. |

### Python Packages

Dependencies declared in `pyproject.toml` (and `requirements.txt`):

| Package | Version Constraint | Purpose |
| --- | --- | --- |
| `langgraph` | `~=1.3.3` | Stateful multi-agent & ReAct graph orchestration |
| `langchain` | `~=1.7.0` | Core LLM / tool abstractions |
| `langchain-openai` | `~=1.8.10` | `ChatOpenAI` client configured for OpenRouter |
| `langchain-community` | `~=0.4.2` | Community integrations (DuckDuckGo search helper) |
| `langchain-tavily` | `~=0.2.18` | `TavilySearch` tool integration |
| `tavily` | `~=1.1.0` | Tavily Python client |
| `ddgs` | `~=9.16.3` | DuckDuckGo search backend (`fetch_web_content_ddg`) |
| `boto3` | `~=1.45.1` | AWS S3 data lake client |
| `pandas` | `~=3.1.2` | Tabular data analysis |
| `pydantic` | `~=2.14.4` | Typed graph state schemas |
| `dotenv` | `~=0.9.9` | Loads environment variables from `.env` |
| `ipython` | `~=9.19.1` | `IPython.display.Image` for saving graph PNGs |
| `ipykernel` | `>=7.4.0` | Jupyter kernel support (`pyproject.toml` only) |

---

## How to Run It

### 1. Install Dependencies

**Option A — Using `uv` (recommended):**

```bash
uv sync
```


### 2. Configure Credentials & Runtime

1. Add `OPENROUTER_API_KEY` and `TAVILY_API_KEY` to `.env` (see [Environment Variables](#environment-variables)).
2. *(For `DataLakeDevAgent`)* Ensure AWS credentials are configured for the `default` profile (e.g. `aws configure`), with access to S3 in `ap-south-1` (or instantiate `AWSDataLake(aws_region=..., aws_profile=...)` with your own values).
3. *(For `AnalystAgent`)* Start Docker and optionally pre-pull the sandbox image:

   ```bash
   docker pull python:3.13-slim
   ```

   > **Note:** `tools/analyst.py` uses `python:3.13-slim`, which does not pre-install `pandas` or `numpy`. Pure Python / standard-library scripts work out of the box; to support `pandas`/`numpy` inside the container, swap the image name in `tools/analyst.py` for a custom image that has them installed.

### 3. Run the Multi-Agent Orchestrator

```bash
uv run python main.py
```

*(or `uv run python -m agents.router` — if using `pip`/venv directly, replace `uv run python` with `python`.)*

When prompted, enter a natural-language query. The script will:
1. Save the compiled orchestrator graph to `images/main_agent_graph.png`.
2. Route your query to `webber`, `datalake`, or `insightsanalyst`.
3. Print the routing decision and final answer to the console.
4. Save the full execution trace to `sample_results/main_agent_response.txt`.

**Example Queries:**

- **Web search (`webber`):** `"What is the latest news on Oracle?"`
- **Data lake (`datalake`):** `"List all buckets available in my AWS data lake."`
- **Data analysis (`insightsanalyst`):** `"Analyze how many products we have in each category in uploads/products.csv."`

### 4. Run Individual Agents & Utilities

```bash
# Run the web search agent standalone (also updates images/webber_agent_graph.png)
uv run python -m agents.webber

# Run the analyst agent standalone on uploads/products.csv
# (saves images/analyst_agent_graph.png and sample_results/analyst_agent_response.md)
uv run python -m agents.analyst

# Generate the DataLake agent graph image
# (example S3 queries are commented out inside agents/datalake.py)
uv run python -m agents.datalake

# Smoke-test the OpenRouter LLM connection
uv run python -m utils.llm

# Test web search helpers directly
uv run python -m utils.web_utils

# Test AWSDataLake S3 operations directly (WARNING: runs live S3 calls on bucket "fde-fedex-agent")
uv run python -m utils.awsdatalake
```

> **Note:** `utils/web_utils.py`'s `__main__` block accesses `tavily_response["results"][0]["title"]`, while `fetch_web_content_tavily()` already returns `results[0]`, so the Tavily print line will raise a `KeyError` unless adjusted.

---

## License

MIT License — see [LICENSE](LICENSE).
