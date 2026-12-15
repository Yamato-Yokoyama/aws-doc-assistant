"""Run questions_v1.jsonl (43 questions) on each version, from scratch.

Written by Claude (2026-11-24) at Yamato's request ("run from scratch").
Reuses recall_at_k / ndcg_at_k / load_questions from run_eval.py (Yamato's).

Every version fetches k=10 per search call (official MCP max = 10).
v1_multi: 3 rewrites x 10 -> up to 30 candidates (duplicate URLs removed).

Metrics per question (answerable only):
    recall@5, recall@10, ndcg@5, recall@all (any position in the candidate list)
Unanswerable questions: no recall; retrieved URLs saved for later
(abstain rate needs the answer step, not retrieval).

Output: eval/results/v1set_<version>.json
Usage:  .venv/bin/python eval/run_eval_v1.py [version ...]
"""

import json
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_eval import load_questions, recall_at_k, ndcg_at_k  # noqa: E402

FETCH_K = 10
HF_MODEL = "hf:meta-llama/Llama-3.1-8B-Instruct"  # HF Inference API needs paid credits (11-24: "Purchase pre-paid credits" error) -> not run


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def summarize(rows, key):
    """Mean of `key` overall and by type / level / noise / constraint (answerable only)."""
    ans = [r for r in rows if r["answerable"]]
    out = {"all": mean([r[key] for r in ans])}
    for field in ["type", "level", "noise", "constraint"]:
        groups = {}
        for r in ans:
            groups.setdefault(str(r[field]), []).append(r[key])
        out[field] = {g: round(mean(v), 3) for g, v in groups.items()}
    return out


def run(version, search_fn, qs):
    rows = []
    for q in qs:
        for attempt in range(5):  # network resets happened (11-24): retry
            try:
                docs = search_fn(q["question"], k=FETCH_K)
                break
            except Exception as e:
                print(f"  retry {attempt + 1} after {type(e).__name__}: {str(e)[:150]}")
                time.sleep(30 * (attempt + 1))  # Gemini rate limit (429) needs a longer wait
        else:
            raise RuntimeError(f"failed 5 times on question {q['id']}")
        query = getattr(getattr(search_fn, "func", search_fn), "last_search", None)  # partial -> inner fn
        retrieved = [d.url for d in docs]
        row = {k: q.get(k) for k in ["id", "question", "type", "service", "level", "noise", "pair_id", "constraint", "answerable", "relevant_urls"]}
        row.update({"query": query, "retrieved_urls": retrieved, "n_candidates": len(retrieved)})
        if q["answerable"]:
            rel = q["relevant_urls"]
            row["recall@5"] = recall_at_k(retrieved, rel, 5)
            row["recall@10"] = recall_at_k(retrieved, rel, 10)
            row["recall@all"] = recall_at_k(retrieved, rel, len(retrieved))
            row["ndcg@5"] = ndcg_at_k(retrieved, rel, 5)
            print(f"[{version}] {q['id']:>2} r@5={row['recall@5']:.2f} r@10={row['recall@10']:.2f} r@all={row['recall@all']:.2f} n={len(retrieved)}")
        else:
            print(f"[{version}] {q['id']:>2} (unanswerable) n={len(retrieved)}")
        rows.append(row)

    summary = {m: summarize(rows, m) for m in ["recall@5", "recall@10", "recall@all", "ndcg@5"]}
    print(f"[{version}] mean r@5={summary['recall@5']['all']:.3f} r@10={summary['recall@10']['all']:.3f} "
          f"r@all={summary['recall@all']['all']:.3f} ndcg@5={summary['ndcg@5']['all']:.3f}")
    return {"version": version, "question_set": "questions_v1.jsonl", "fetch_k": FETCH_K,
            "summary": summary, "result": rows}


if __name__ == "__main__":
    from docassist.retrieve import backends, mcp, rerank, rewrite

    fns = {
        "v0_mcp": mcp.search,
        "v0_rewrite": rewrite.rewrite_search,
        "v1_multi": rewrite.multi_rewrite_search,
        # multi-model (Claude 2026-11-24): same multi rewrite, different LLM for the rewrite
        "v1_multi_lite": partial(rewrite.multi_rewrite_search, model="gemini-3.5-flash-lite"),
        "v1_multi_hf": partial(rewrite.multi_rewrite_search, model=HF_MODEL),
        "v1_multi_groq": partial(rewrite.multi_rewrite_search, model="groq:openai/gpt-oss-20b"),
        # v2 (Claude 2026-12-15): v1_multi -> BGE reranker (pretrained, no fine-tuning yet)
        "v2_rerank": rerank.multi_rerank_search,
        "v2_fusion": rerank.multi_fusion_search,
        # swappable backends (Claude 2026-12-16) -> src/docassist/retrieve/backends.py
        # *_local search a corpus that contains the correct pages: compare them with each other, not with mcp
        "bm25_local": backends.get_backend("bm25_local"),
        "tfidf_local": backends.get_backend("tfidf_local"),
        "dense_local": backends.get_backend("dense_local"),
        "v1_multi_graph": lambda q, k=10: backends.expand_with_service_graph(rewrite.multi_rewrite_search(q, k=k)),
        "v2_rerank_groq": partial(rerank.multi_rerank_search, model="groq:openai/gpt-oss-20b"),
    }
    versions = sys.argv[1:] or ["v0_mcp", "v0_rewrite", "v1_multi"]
    qs = load_questions("eval/questions_v1.jsonl")
    for v in versions:
        out = run(v, fns[v], qs)
        path = Path(f"eval/results/v1set_{v}.json")
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print("saved", path)
