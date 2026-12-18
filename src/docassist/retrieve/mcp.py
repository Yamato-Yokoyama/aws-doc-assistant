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
import shutil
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
_LOCAL = PROJECT_ROOT / ".venv" / "bin" / "awslabs.aws-documentation-mcp-server"
# On the Mac: the project's .venv. On Hugging Face Spaces: installed from requirements.txt, found on PATH.
SERVER_PATH = _LOCAL if _LOCAL.exists() else Path(shutil.which("awslabs.aws-documentation-mcp-server") or _LOCAL)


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


async def _read(urls: list[str], max_length: int) -> list[str]:
    """Open each page with the read_documentation tool (one server session)."""
    parameters = StdioServerParameters(command=str(SERVER_PATH), args=[], env=os.environ.copy())
    async with stdio_client(parameters) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            texts = []
            for url in urls:
                result = await session.call_tool(
                    "read_documentation", arguments={"url": url, "max_length": max_length}
                )
                texts.append(result.content[0].text if result.content else "")
            return texts


def read_pages(urls: list[str], max_length: int = 4000) -> list[str]:
    """Full text (markdown, first max_length chars) of each page.

    Added by Claude (2026-12-15): the answer step reads the page body, not only the one-line summary.
    """
    if not urls:
        return []
    return asyncio.run(_read(urls, max_length))


if __name__ == "__main__":
    # quick check: python -m docassist.retrieve.mcp
    for d in search("How do I host a static website on AWS?"):
        print(d.score, d.title, d.url)
