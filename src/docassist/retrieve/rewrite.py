"""Rewrite the question before searching (v0_rewrite).

Why (11-22 v0 eval): without a service name, official search hit only 1/5
(which_service). The LLM adds likely service names before the search.

Flow:
    question -> rewrite (LLM) -> search -> top k Doc

Skeleton by Claude (2026-11-22) at Yamato's request; bodies written by Yamato.
"""

from docassist.generate.answer import call_llm
from docassist.retrieve import mcp
from docassist.retrieve.mcp import Doc


def rewrite(question: str) -> str:
    """Turn the question into a short English search query with likely AWS service names."""
    rewrote_prompt = f"""You rewrite user questions into search queries for the official AWS documentation.

Rules:
- Add the AWS service or feature names that most likely answer the question (e.g. "Amazon S3", "AWS Lambda", "Amazon Bedrock Knowledge Bases").
- Keep the key action words from the question (e.g. "upload", "host static website", "retrieve").
- Drop words that are not about AWS (e.g. "my course project", "for my class").
- One line, under 15 words, in English.
- Return only the query. No quotes, no explanation.

Question: {question}
Query:"""
    
    rewrote = call_llm(rewrote_prompt)
    return rewrote.strip()  # remove leading/trailing whitespace



def rewrite_search(question: str, k: int = 5) -> list[Doc]:
    """rewrite(question) -> mcp.search. Same shape as mcp.search, so run() can take it."""
    result_list = []
    query = rewrite(question)
    rewrite_search.last_search = query  # for debugging
    
    for doc in mcp.search(query, k=k):
        result_list.append(doc)
    
    return result_list




# --- v1_multi (Claude 2026-11-24, Yamato OK'd implementing) ---
# Why: official MCP returns at most 10 results, so k=10 -> 20 did not help.
# Several phrasings -> more candidates (up to n*k, duplicates removed by URL).
# Calling rewrite() 3 times at temperature 0 would give the same text 3 times,
# so one prompt asks for n different phrasings instead.

def rewrite_list(question: str, n: int = 3, model: str | None = None) -> list[str]:
    """Return n different English search queries for the same question."""
    prompt = f"""You rewrite user questions into search queries for the official AWS documentation.

Write {n} DIFFERENT queries for the same question:
1. Guess the AWS service or feature names that most likely answer it (e.g. "Amazon S3", "Amazon Bedrock Knowledge Bases").
2. Describe what the user wants to do, in plain words, without service names.
3. Only the key technical keywords.

Rules:
- Drop words that are not about AWS (e.g. "my course project", "for my class").
- Each query: one line, under 15 words, in English.
- Return exactly {n} lines, one query per line. No numbering, no quotes, no explanation.

Question: {question}
Queries:"""

    text = call_llm(prompt, model=model)
    queries = []
    for line in text.splitlines():
        line = line.strip().lstrip("-*0123456789. ").strip().strip('"')
        if line and line not in queries:
            queries.append(line)
    return queries[:n]


def multi_rewrite_search(question: str, k: int = 10, n: int = 3, model: str | None = None) -> list[Doc]:
    """rewrite_list -> mcp.search for each query -> merge, drop duplicate URLs (first seen order)."""
    queries = rewrite_list(question, n=n, model=model)
    multi_rewrite_search.last_search = queries  # for saving to json / debugging

    seen_urls = set()
    result_list = []
    for query in queries:
        for doc in mcp.search(query, k=k):
            if doc.url in seen_urls:
                continue
            seen_urls.add(doc.url)
            result_list.append(doc)
    return result_list


if __name__ == "__main__":
    # quick check: python -m docassist.retrieve.rewrite
    q = "I am new to AWS. Which feature lets an AI answer questions from my own documents and show where each answer came from?"
    # print(rewrite(q))
    # print(rewrite_search(q))
    # search_fn = rewrite_search
    
    print(rewrite_list(q, n=3))
    search_fn = multi_rewrite_search