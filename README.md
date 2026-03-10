# Orchestrator-Worker Agents

Industry-agnostic orchestrator-worker pattern using LangGraph, LangChain, and MCP tools.

An **orchestrator** (Claude) decomposes a user query into parallel subtasks. **Workers** execute each subtask in an autonomous tool-calling loop using MCP servers (filesystem + web fetch). A **synthesizer** combines all results into a final answer. LangSmith provides observability.

```mermaid
flowchart TD
    Q([User Query]) --> O[Orchestrator]
    O -- "structured output: Plan" --> F{Fan-out via Send API}
    F --> W1[Worker 1<br/>tool-calling loop]
    F --> W2[Worker 2<br/>tool-calling loop]
    F --> WN[Worker N<br/>tool-calling loop]
    W1 -- result --> S[Synthesizer]
    W2 -- result --> S
    WN -- result --> S
    S --> A([Final Answer])

    style O fill:#4a90d9,color:#fff
    style W1 fill:#7c3aed,color:#fff
    style W2 fill:#7c3aed,color:#fff
    style WN fill:#7c3aed,color:#fff
    style S fill:#059669,color:#fff
```

## Stack

| Component | Purpose |
|---|---|
| **LangGraph** | Graph orchestration, `Send` API for fan-out parallelism |
| **LangChain + ChatAnthropic** | LLM calls (Claude), structured output |
| **MCP** (`langchain-mcp-adapters`) | Tool servers — filesystem access, web fetch |
| **LangSmith** | Tracing and observability (optional) |

## Project structure

```
main.py              # entry point
src/
  schemas.py          # Pydantic models + LangGraph state (TypedDict)
  nodes.py            # orchestrator, worker, synthesizer node functions
  graph.py            # graph wiring and compilation
  mcp.py              # MCP client setup and tool loading
```

## Setup

Requires Python 3.11+ and Node.js (for the filesystem MCP server).

```bash
# install dependencies
uv sync

# configure environment
cp .env.example .env
# edit .env — set ANTHROPIC_API_KEY (required)
# optionally set LANGCHAIN_API_KEY for LangSmith tracing

# create test data
mkdir -p data/mcp-demo
echo "Hello MCP" > data/mcp-demo/test.txt

# run
uv run python main.py
```

## How it works

1. **Orchestrator** — receives the user query, calls Claude with `with_structured_output(Plan)` to produce a list of `Subtask` objects.
2. **Fan-out** — LangGraph's `Send` API dispatches each subtask to a parallel `worker` node.
3. **Worker** — a manual tool-calling loop: binds MCP tools to Claude, invokes the LLM, executes any tool calls, feeds results back, and repeats until the LLM returns a final text answer.
4. **Synthesizer** — collects all `worker_results` (via the `operator.add` reducer) and asks Claude to produce one coherent answer.

Workers have access to two MCP servers:
- **filesystem** — read/write/search files in the configured `ALLOWED_DIR`
- **fetch** — retrieve and parse web pages

## LangSmith observability

Set these in `.env` to enable tracing:

```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_...
LANGCHAIN_PROJECT=orchestrator-worker-mcp
```

Traces show the full graph execution: orchestrator planning, parallel worker tool calls, and synthesis.
