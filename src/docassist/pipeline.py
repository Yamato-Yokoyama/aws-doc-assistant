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


RANKINGS = ("search", "fusion", "rerank")  # 12-16 eval: search best overall; see docs/failure_report.md


def clean_title(title: str, url: str) -> str:
    """MCP titles are sometimes code or very long -> first line, or a name made from the URL."""
    first = (title or "").strip().splitlines()[0] if (title or "").strip() else ""
    looks_bad = (not first) or len(first) > 100 or any(t in first for t in ("import ", "=", "{", "print("))
    if looks_bad:
        slug = url.rstrip("/").split("/")[-1].split("?")[0].removesuffix(".html")
        first = slug.replace("-", " ").replace("_", " ").strip() or url
    return first


def ask(question: str, ranking: str = "search", top_pages: int = 3, llm: str | None = None, beginner: bool = False,
        search_fn=None, read_fn=None, rerank_model=None, answer_fn=None, use_rerank: bool | None = None) -> Result:
    """Run A once. The *_fn / *_model arguments exist so tests can swap in fakes.

    ranking: "search" (default, best Recall@5 so far) | "fusion" | "rerank". use_rerank is the old switch (True -> "rerank", False -> "search").
    """
    if use_rerank is not None:
        ranking = "rerank" if use_rerank else "search"
    if ranking not in RANKINGS:
        raise ValueError(f"ranking must be one of {RANKINGS}")
    search_fn = search_fn or search_candidates
    read_fn = read_fn or mcp.read_pages
    answer_fn = answer_fn or answer
    t = {}

    s = time.perf_counter()
    queries, docs = search_fn(question)
    t["search"] = time.perf_counter() - s

    s = time.perf_counter()
    if ranking == "rerank":
        docs = rerank.rerank(question, docs, model=rerank_model)
    elif ranking == "fusion":
        docs = rerank.rrf_fuse(docs, rerank.rerank(question, docs, model=rerank_model))
    t["rerank"] = time.perf_counter() - s

    s = time.perf_counter()
    top = docs[:top_pages]
    bodies = read_fn([d.url for d in top])
    used = [Doc(title=clean_title(d.title, d.url), url=d.url, text=b or d.text, score=d.score) for d, b in zip(top, bodies)]
    t["read"] = time.perf_counter() - s

    s = time.perf_counter()
    ans = answer_fn(question, used, beginner=beginner) if beginner else answer_fn(question, used)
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
