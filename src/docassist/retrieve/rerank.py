"""v2: rerank candidates with a pretrained cross-encoder (BGE reranker).

Why (11-24 eval): v1_multi gets more candidates (recall@all up), but the
order from the MCP search is weak -> rerank the merged list by reading
(question, title + summary) pairs together with an encoder.

Flow:
    question + candidates (list[Doc]) -> CrossEncoder.predict -> sorted list[Doc]

Written by Claude (2026-12-15) at Yamato's request (minimal version for 12-16).
Later: fine-tune this model on (question, relevant page) pairs -> v3.
"""

from functools import lru_cache

from docassist.retrieve.mcp import Doc

DEFAULT_MODEL = "BAAI/bge-reranker-base"


@lru_cache(maxsize=2)
def load_model(name: str = DEFAULT_MODEL):
    """Load once and keep in memory (the first call downloads ~1GB)."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name, max_length=512)


def doc_text(d: Doc) -> str:
    """What the reranker reads for one candidate."""
    return f"{d.title}\n{d.text}"


def rerank(question: str, docs: list[Doc], top_n: int | None = None, model=None) -> list[Doc]:
    """Score each (question, doc) pair, return docs sorted by score (higher = better).

    model: anything with .predict(list[tuple[str, str]]) -> scores. None -> BGE reranker.
    (Tests pass a fake model so they run without downloading.)
    """
    if not docs:
        return []
    model = model or load_model()
    scores = model.predict([(question, doc_text(d)) for d in docs])
    ranked = []
    for d, s in zip(docs, scores):
        ranked.append(Doc(title=d.title, url=d.url, text=d.text, score=float(s)))
    ranked.sort(key=lambda d: d.score, reverse=True)
    return ranked[:top_n] if top_n else ranked


def multi_rerank_search(question: str, k: int = 10, n: int = 3, model: str | None = None) -> list[Doc]:
    """v2_rerank = v1_multi (3 rewrites x k) -> rerank. Same shape as mcp.search for the eval."""
    from docassist.retrieve.rewrite import multi_rewrite_search

    docs = multi_rewrite_search(question, k=k, n=n, model=model)
    multi_rerank_search.last_search = getattr(multi_rewrite_search, "last_search", None)
    return rerank(question, docs)


def rrf_fuse(search_order: list[Doc], reranked: list[Doc], c: int = 60, w_rerank: float = 1.0) -> list[Doc]:
    """Reciprocal Rank Fusion: mix the MCP search order and the reranker order.

    Why (12-16 eval): the BGE reranker alone dropped recall@5 0.605 -> 0.289. It pushed
    code examples / guides with many overlapping words above beginner pages
    ("What is Bedrock", "Getting started"). MCP's own order knows which pages are
    popular / canonical, so keep it and let the reranker only nudge.
    score = 1/(c + rank_search) + w_rerank * 1/(c + rank_rerank)
    """
    pos_r = {d.url: i for i, d in enumerate(reranked)}
    fused = []
    for i, d in enumerate(search_order):
        s = 1 / (c + i + 1) + w_rerank / (c + pos_r.get(d.url, len(reranked)) + 1)
        fused.append(Doc(title=d.title, url=d.url, text=d.text, score=s))
    fused.sort(key=lambda d: d.score, reverse=True)
    return fused


def multi_fusion_search(question: str, k: int = 10, n: int = 3, model: str | None = None) -> list[Doc]:
    """v2_fusion = v1_multi -> rerank -> RRF with the original order."""
    from docassist.retrieve.rewrite import multi_rewrite_search

    docs = multi_rewrite_search(question, k=k, n=n, model=model)
    multi_fusion_search.last_search = getattr(multi_rewrite_search, "last_search", None)
    return rrf_fuse(docs, rerank(question, docs))


if __name__ == "__main__":
    # quick check: python -m docassist.retrieve.rerank
    q = "Which AWS service can store my photos and backups online?"
    for d in multi_rerank_search(q)[:5]:
        print(f"{d.score:.3f}", d.title, d.url)
