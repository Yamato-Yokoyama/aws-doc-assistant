"""Run the 30 questions on each retriever and save the numbers.

questions.jsonl (one line per question), e.g.:
    {"id": 1, "question": "...", "relevant_urls": ["https://docs.aws.amazon.com/..."], "negation": false}

Metrics (MVP): Recall@k, nDCG@k  (k = 5)
Output: eval/results/<version>.json  -> table + graph in notebooks/

TODO (Yamato):
    - Write the 30 questions (a few with negation)
    - Decide k
"""

import json
import math
from pathlib import Path

def load_questions(path: str = "eval/questions.jsonl") -> list[dict]:
    path = Path(path)
    questions = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip() == "":
                continue
            # print(line)
            questions.append(json.loads(line))
    return questions

def recall_at_k(retrieved_urls: list[str], relevant_urls: list[str], k: int) -> float:
    """Share of relevant urls found in the top k."""
    
    if k <= 0:
        return 0.0
    
    len_retrieved = len(retrieved_urls)
    if len_retrieved == 0:
        return 0.0
    
    len_relevant = len(relevant_urls)
    if len_relevant == 0:
        return 0.0
    
    found = 0
    set_relevant = set(relevant_urls)
    
    for url in set_relevant:
        if url in retrieved_urls[:k]:
            found += 1
            
    return found / len_relevant

def ndcg_at_k(retrieved_urls: list[str], relevant_urls: list[str], k: int) -> float:
    """Rewards relevant urls that appear higher in the list.

    Relevance is 0/1. A hit at rank r (1-based) is worth 1 / log2(r + 1):
    rank 1 = 1.0, rank 2 = 0.63, rank 3 = 0.5, rank 5 = 0.39.
    DCG = sum of those. Ideal DCG = all relevant urls at the top. nDCG = DCG / ideal.
    (Implemented by Claude 2026-11-22 at Yamato's request.)
    """
    if k <= 0 or not relevant_urls:
        return 0.0

    set_relevant = set(relevant_urls)
    dcg = 0.0
    seen = set()
    for rank, url in enumerate(retrieved_urls[:k], start=1):
        if url in set_relevant and url not in seen:  # count each relevant url once
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(url)

    n_ideal = min(len(set_relevant), k)
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, n_ideal + 1))
    return dcg / ideal_dcg


def run(version: str, search_fn, k: int = 5) -> dict:
    """Run all questions through search_fn, return mean scores. version = "v0_mcp" / "v1_bm25" / "v1_hybrid"."""
    qs = load_questions()
    scores = []
    ndcg_scores = []
    result = []
    
    for q in qs:
        question = q["question"]
        relevant_urls = q["relevant_urls"]
        service_name = q["service"]
        type = q["type"]
        
        docs = search_fn(question, k=k)
        query = getattr(search_fn, "last_search", None)  # for debugging
        retrieved_urls = [doc.url for doc in docs]
        
        recall = recall_at_k(retrieved_urls, relevant_urls, k=k)
        scores.append(recall)
        ndcg = ndcg_at_k(retrieved_urls, relevant_urls, k=k)
        ndcg_scores.append(ndcg)

        print(f"recall@{k}: {recall:.3f}  ndcg@{k}: {ndcg:.3f}  question: {question}  service: {service_name}  type: {type}  query: {query}")
        entry = {"id": q["id"], "question": question, "service": service_name, "type": type, "relevant_urls": relevant_urls, "retrieved_urls": retrieved_urls, "recall@k": recall, "ndcg@k": ndcg, "query": query}
        result.append(entry)

    mean_recall = sum(scores) / len(scores)
    mean_ndcg = sum(ndcg_scores) / len(ndcg_scores)
    print(f"mean recall@{k} for {version}: {mean_recall:.3f}  mean ndcg@{k}: {mean_ndcg:.3f}")
    return {"version": version, "k": k, "result": result, "mean_recall": mean_recall, "mean_ndcg": mean_ndcg}

if __name__ == "__main__":
    from docassist.retrieve import mcp

    qs = load_questions()
    
    for version in ["v0_mcp", "v0_rewrite"]:
        if version == "v0_mcp":
            search_fn = mcp.search
        elif version == "v0_rewrite":
            from docassist.retrieve import rewrite
            search_fn = rewrite.rewrite_search
        elif version == "v1_bm25":
            from docassist.retrieve import bm25
            search_fn = bm25.search
        elif version == "v1_hybrid":
            from docassist.retrieve import hybrid
            search_fn = hybrid.search
        else:
            raise ValueError(f"Unknown version: {version}")
        
        # k sweep (Claude 2026-11-22): is the right page found but ranked low?
        # Only v0_mcp (no Gemini call). k=5 keeps the old file name.
        ks = [5, 10, 20] if version == "v0_mcp" else [5]
        for k in ks:
            output = run(version, search_fn, k=k)
            name = version if k == 5 else f"{version}_k{k}"
            if version == "v0_rewrite":
                # keep every run (Claude 2026-11-22): v0_rewrite_run1.json, _run2.json ...
                # then compare with: python eval/compare_runs.py
                n = 1
                while Path(f"eval/results/{name}_run{n}.json").exists():
                    n += 1
                name = f"{name}_run{n}"
            with open(f"eval/results/{name}.json", "w", encoding="utf-8") as f:
                json.dump(output, f, indent=2, ensure_ascii=False)

    # question = qs[3]["question"]
    # relevant_urls = qs[3]["relevant_urls"]

    # docs = mcp.search(question, k=5)
    # retrieved_urls = [doc.url for doc in docs]

    # print(retrieved_urls)
    # print(recall_at_k(retrieved_urls, relevant_urls, k=5))
    