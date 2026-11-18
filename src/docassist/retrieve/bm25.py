"""v1 retriever: my own BM25 over AWS doc pages (reuse ConstraintRAG skeleton).

Flow:
    pages -> chunks -> BM25 index -> search(question) -> list[Doc]

TODO (Yamato):
    - Decide which pages to load (pages collected from MCP? limit services?)
    - Chunk size / overlap
    - Tokenizer (lowercase, split, stopwords?)
"""

from docassist.retrieve.mcp import Doc


def load_pages(path: str) -> list[Doc]:
    """Load saved AWS doc pages (title, url, text) from disk."""
    raise NotImplementedError


def chunk(docs: list[Doc], size: int = 500, overlap: int = 50) -> list[Doc]:
    """Split each page into chunks. Keep title and url on every chunk (for sources)."""
    raise NotImplementedError


def build_index(chunks: list[Doc]):
    """Build the BM25 index from the chunks."""
    raise NotImplementedError


def search(question: str, k: int = 5) -> list[Doc]:
    """Same interface as mcp.search -> easy to swap in generate / eval."""
    raise NotImplementedError
