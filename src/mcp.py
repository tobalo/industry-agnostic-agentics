"""MCP client setup — loads filesystem and fetch tool servers."""

from langchain_mcp_adapters.client import MultiServerMCPClient


async def load_mcp_tools(allowed_dir: str) -> list:
    """
    Create a MultiServerMCPClient with two MCP servers and return tools.

    Servers:
      - filesystem  (npx @modelcontextprotocol/server-filesystem)
      - fetch       (python -m mcp_server_fetch)
    """
    client = MultiServerMCPClient(
        {
            "filesystem": {
                "transport": "stdio",
                "command": "npx",
                "args": [
                    "-y",
                    "@modelcontextprotocol/server-filesystem",
                    allowed_dir,
                ],
            },
            "fetch": {
                "transport": "stdio",
                "command": "python",
                "args": ["-m", "mcp_server_fetch"],
            },
        }
    )
    tools = await client.get_tools()
    print(f"[MCP] Loaded {len(tools)} tools:")
    for t in tools:
        print(f"  - {t.name}")
    return tools
