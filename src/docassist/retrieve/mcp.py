"""v0 retriever: search with the official AWS Documentation MCP Server.

Flow:
    question -> MCP server (search tool) -> top pages -> list of Doc

TODO (Yamato):
    1. Read the MCP server README: how to start it, tool names, response shape.
    2. Start the server from Python (stdio client in the `mcp` package).
    3. Call the search tool with the question, keep the top k results.
    4. (Optional) Call the "read page" tool to get the full text of each page.
"""

from dataclasses import dataclass


@dataclass
class Doc:
    """One search result. Same shape for v0 (MCP) and v1 (BM25 / hybrid)."""
    title: str
    url: str
    text: str
    score: float | None = None


def search(question: str, k: int = 5) -> list[Doc]:
    """Return the top k AWS doc pages for the question (v0 = official MCP search).

    - Input: question in English
    - Output: list[Doc], best first
    """
    # pseudo:
    #   open MCP session
    #   results = call search tool(question, limit=k)
    #   for r in results: make Doc(title, url, text or snippet)
    #   return docs
    raise NotImplementedError


if __name__ == "__main__":
    # quick check: python -m docassist.retrieve.mcp
    # for d in search("How do I host a static website on AWS?"): print(d.title, d.url)
    pass
