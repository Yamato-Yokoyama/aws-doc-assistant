"""Run the 30 questions on each retriever and save the numbers.

questions.jsonl (one line per question), e.g.:
    {"id": 1, "question": "...", "relevant_urls": ["https://docs.aws.amazon.com/..."], "negation": false}

Metrics (MVP): Recall@k, nDCG@k  (k = 5)
Output: eval/results/<version>.json  -> table + graph in notebooks/

TODO (Yamato):
    - Write the 30 questions (a few with negation)
    - Decide k
"""


def load_questions(path: str = "eval/questions.jsonl") -> list[dict]:
    raise NotImplementedError


def recall_at_k(retrieved_urls: list[str], relevant_urls: list[str], k: int) -> float:
    """Share of relevant urls found in the top k."""
    raise NotImplementedError


def ndcg_at_k(retrieved_urls: list[str], relevant_urls: list[str], k: int) -> float:
    """Rewards relevant urls that appear higher in the list."""
    raise NotImplementedError


def run(version: str, search_fn, k: int = 5) -> dict:
    """Run all questions through search_fn, return mean scores. version = "v0_mcp" / "v1_bm25" / "v1_hybrid"."""
    raise NotImplementedError


if __name__ == "__main__":
    # pseudo:
    #   from docassist.retrieve import mcp, bm25, hybrid
    #   for name, fn in [("v0_mcp", mcp.search), ("v1_bm25", bm25.search), ("v1_hybrid", hybrid.search)]:
    #       save run(name, fn) to eval/results/<name>.json
    pass
