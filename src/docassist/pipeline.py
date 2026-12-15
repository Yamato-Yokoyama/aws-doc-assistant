"""A = normal RAG, end to end (minimal version for 12-16).

Flow:
    question
      -> rewrite into 3 search queries (LLM)          rewrite.rewrite_list
      -> official AWS docs MCP search, merge           mcp.search
      -> rerank with a pretrained cross-encoder        rerank.rerank   (use_rerank=False -> MCP order)
      -> read the top pages' body text                 mcp.read_pages
      -> answer with [n] citations                     generate.answer

Written by Claude (2026-12-15) at Yamato's request. Each step is timed so the
UI and logs show where the time goes. B (agentic RAG) will call these steps as tools.
"""

import time
from dataclasses import dataclass, field

from docassist.generate.answer import Answer, answer
from docassist.retrieve import mcp, rerank, rewrite
from docassist.retrieve.mcp import Doc


@dataclass
class Result:
    question: str
    queries: list[str]
    candidates: list[Doc]          # after rerank (or MCP order), all of them
    used: list[Doc]                # top pages given to the LLM (with body text)
    answer: Answer
    timings: dict[str, float] = field(default_factory=dict)


def search_candidates(question: str, k: int = 10, n: int = 3, llm: str | None = None) -> tuple[list[str], list[Doc]]:
    docs = rewrite.multi_rewrite_search(question, k=k, n=n, model=llm)
    return rewrite.multi_rewrite_search.last_search, docs


def ask(question: str, use_rerank: bool = True, top_pages: int = 3, llm: str | None = None,
        search_fn=None, read_fn=None, rerank_model=None, answer_fn=None) -> Result:
    """Run A once. The *_fn / *_model arguments exist so tests can swap in fakes."""
    search_fn = search_fn or search_candidates
    read_fn = read_fn or mcp.read_pages
    answer_fn = answer_fn or answer
    t = {}

    s = time.perf_counter()
    queries, docs = search_fn(question)
    t["search"] = time.perf_counter() - s

    s = time.perf_counter()
    if use_rerank:
        docs = rerank.rerank(question, docs, model=rerank_model)
    t["rerank"] = time.perf_counter() - s

    s = time.perf_counter()
    top = docs[:top_pages]
    bodies = read_fn([d.url for d in top])
    used = [Doc(title=d.title, url=d.url, text=b or d.text, score=d.score) for d, b in zip(top, bodies)]
    t["read"] = time.perf_counter() - s

    s = time.perf_counter()
    ans = answer_fn(question, used)
    t["answer"] = time.perf_counter() - s

    return Result(question=question, queries=queries or [], candidates=docs, used=used, answer=ans, timings=t)


if __name__ == "__main__":
    # python -m docassist.pipeline "your question"
    import sys

    q = " ".join(sys.argv[1:]) or "Which AWS service can store my photos and backups online?"
    r = ask(q)
    print("queries:", r.queries)
    print(r.answer.text)
    for i, d in enumerate(r.used, 1):
        print(f"[{i}] {d.title} {d.url}")
    print({k: round(v, 1) for k, v in r.timings.items()})
