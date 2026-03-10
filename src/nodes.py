"""LangGraph node functions: orchestrator, worker, and synthesizer."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Send

from src.schemas import Plan, State, Subtask, WorkerState

# Populated at runtime by main.py (after load_dotenv) before the graph runs.
llm = None
mcp_tools: list = []


# -- Orchestrator node ------------------------------------------------------


async def orchestrator(state: State) -> dict:
    """Use structured output to decompose the user query into subtasks."""
    plan: Plan = await llm.with_structured_output(Plan).ainvoke(
        [
            HumanMessage(
                content=(
                    "You are a planning agent. Break the following query into "
                    "small, independent subtasks that can be executed in parallel. "
                    "For each subtask, indicate whether it needs web fetching "
                    "(needs_fetch) or filesystem access (needs_filesystem).\n\n"
                    f"Query: {state['query']}"
                )
            )
        ]
    )
    print(f"\n[Orchestrator] Created {len(plan.subtasks)} subtasks:")
    for i, st in enumerate(plan.subtasks, 1):
        flags = [f for f in ("fetch", "filesystem") if getattr(st, f"needs_{f}")]
        suffix = f" [{', '.join(flags)}]" if flags else ""
        print(f"  {i}. {st.description}{suffix}")
    return {"subtasks": plan.subtasks}


def assign_workers(state: State) -> list[Send]:
    """Fan-out: emit one Send per subtask so workers run in parallel."""
    return [Send("worker", {"subtask": st}) for st in state["subtasks"]]


# -- Worker node -------------------------------------------------------------


async def worker(state: WorkerState) -> dict:
    """
    Mini tool-calling agent loop.

    Binds MCP tools to Claude, sends the subtask, and loops:
    tool_calls → execute → feed results back, until the LLM returns text.
    """
    raw = state["subtask"]
    subtask = raw if isinstance(raw, Subtask) else Subtask(**raw)
    print(f"\n[Worker] Starting: {subtask.description}")

    tools = mcp_tools
    worker_llm = llm.bind_tools(tools) if tools else llm

    messages = [
        HumanMessage(
            content=(
                "You are a worker agent with access to tools. "
                "Complete the following task and return a concise answer.\n\n"
                f"Task: {subtask.description}"
            )
        )
    ]

    for _ in range(10):
        response: AIMessage = await worker_llm.ainvoke(messages)
        messages.append(response)

        if not response.tool_calls:
            break

        for tc in response.tool_calls:
            print(f"  [Tool] {tc['name']}({tc['args']})")
            tool = next((t for t in tools if t.name == tc["name"]), None)
            if tool is None:
                result = f"Error: tool '{tc['name']}' not found"
            else:
                try:
                    result = await tool.ainvoke(tc["args"])
                except Exception as e:
                    result = f"Error: {e}"
            messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

    final_text = (
        response.content
        if isinstance(response.content, str)
        else str(response.content)
    )
    print(f"[Worker] Done: {subtask.description[:60]}...")
    return {"worker_results": [final_text]}


# -- Synthesizer node --------------------------------------------------------


async def synthesizer(state: State) -> dict:
    """Combine all worker results into one coherent final answer."""
    if not state.get("worker_results"):
        return {"final_answer": "No results were produced."}

    numbered = "\n\n".join(
        f"--- Result {i} ---\n{r}"
        for i, r in enumerate(state["worker_results"], 1)
    )
    response = await llm.ainvoke(
        [
            HumanMessage(
                content=(
                    "You are a synthesis agent. Combine the following worker "
                    "results into a single, coherent answer. Preserve key "
                    "details and resolve any contradictions.\n\n"
                    f"Original query: {state['query']}\n\n"
                    f"Worker results:\n{numbered}"
                )
            )
        ]
    )
    final = (
        response.content
        if isinstance(response.content, str)
        else str(response.content)
    )
    print(f"\n[Synthesizer] Final answer composed ({len(final)} chars)")
    return {"final_answer": final}
