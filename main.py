"""Entry point — load MCP tools, build graph, run a sample query."""

import asyncio
import os

from dotenv import load_dotenv

load_dotenv()

# Disable LangSmith tracing unless a valid API key is configured.
if not os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_TRACING_V2"] = "false"

from langchain_anthropic import ChatAnthropic

from src import nodes
from src.graph import build_graph
from src.mcp import load_mcp_tools


async def main():
    allowed_dir = os.path.abspath(os.getenv("ALLOWED_DIR", "./data/mcp-demo"))

    # 1. Inject LLM + MCP tools into the nodes module
    nodes.llm = ChatAnthropic(model="claude-sonnet-4-20250514", max_tokens=4096)
    nodes.mcp_tools = await load_mcp_tools(allowed_dir)

    # 2. Build the orchestrator-worker graph
    app = build_graph()

    # 3. Run a sample query
    query = (
        f"Read the contents of the file {allowed_dir}/test.txt, and also "
        "fetch the webpage at https://httpbin.org/get and summarize both results."
    )
    print(f"\n[Query] {query}\n")
    result = await app.ainvoke({"query": query})

    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)
    print(result["final_answer"])


if __name__ == "__main__":
    asyncio.run(main())
