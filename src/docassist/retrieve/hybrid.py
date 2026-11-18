"""v1.5 retriever: BM25 + embeddings combined.

TODO (Yamato):
    - Embedding model (choose later)
    - How to combine: score mix (alpha) or RRF (reciprocal rank fusion)
"""

from docassist.retrieve.mcp import Doc


def search(question: str, k: int = 5) -> list[Doc]:
    """Same interface as mcp.search / bm25.search."""
    # pseudo:
    #   bm25_hits  = bm25.search(question, k=50)
    #   dense_hits = embed search(question, k=50)
    #   merge (RRF or weighted) -> top k
    raise NotImplementedError
