"""v0 retriever: search with the official AWS Documentation MCP Server.

Flow:
    question -> MCP server (search_documentation) -> top pages -> list of Doc

Written by Claude (2026-11-19) at Yamato's request; Yamato reads and explains it.

Later (optional):
    - Call the "read page" tool to get the full text of each page
      (text is only a one-line summary for now).
"""

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


@dataclass
class Doc:
    """One search result. Same shape for v0 (MCP) and v1 (BM25 / hybrid)."""
    title: str
    url: str
    text: str
    score: float | None = None


# mcp.py is at aws-doc-assistant/src/docassist/retrieve/mcp.py
# parents[0]=retrieve, [1]=docassist, [2]=src, [3]=aws-doc-assistant
PROJECT_ROOT = Path(__file__).resolve().parents[3]
SERVER_PATH = PROJECT_ROOT / ".venv" / "bin" / "awslabs.aws-documentation-mcp-server"


async def _search(question: str, k: int) -> list[Doc]:
    """Talk to the MCP server (async). Used only inside this file."""
    parameters = StdioServerParameters(
        command=str(SERVER_PATH),
        args=[],
        env=os.environ.copy(),
    )

    # start the server and open a session (closed automatically at the end)
    async with stdio_client(parameters) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            result = await session.call_tool(
                "search_documentation",
                arguments={"search_phrase": question, "limit": k},
            )

            # result.structured_content["search_results"] = list of hits
            docs = []
            for hit in result.structured_content["search_results"]:
                docs.append(
                    Doc(
                        title=hit["title"],
                        url=hit["url"],
                        text=hit["context"],       # one-line summary, not full text
                        score=hit["rank_order"],   # 1 = best (smaller is better)
                    )
                )
            return docs


def search(question: str, k: int = 5) -> list[Doc]:
    """Return the top k AWS doc pages for the question (v0 = official MCP search).

    Normal (non-async) function, so answer.py / eval can call it
    the same way as bm25.search.
    """
    return asyncio.run(_search(question, k))


if __name__ == "__main__":
    # quick check: python -m docassist.retrieve.mcp
    for d in search("How do I host a static website on AWS?"):
        print(d.score, d.title, d.url)
