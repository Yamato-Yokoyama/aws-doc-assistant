"""Where does each version fail? Per-question failure stage + what kind of pages took the top spots.

Written by Claude (2026-12-16). Reads eval/results/v1set_<version>.json (run_eval_v1.py output).
Usage: .venv/bin/python eval/analyze_failures.py v1_multi v2_rerank v2_fusion

Failure stage per answerable question (first relevant URL position p, 0-based):
    ok_top5        p < 5
    ranked_low     candidates contain it, but p >= 5  -> ranking problem
    not_retrieved  not in the candidates at all       -> search / rewrite problem
"""

import json
import sys
from collections import Counter
from pathlib import Path


def page_kind(url: str) -> str:
    """Rough kind of AWS doc page, from the URL."""
    u = url.lower()
    for key, name in [("code-library", "code example"), ("code_examples", "code example"), ("_example", "code example"),
                      ("/cli/", "CLI reference"), ("prescriptive-guidance", "prescriptive guidance"),
                      ("/solutions/", "solution guide"), ("whitepapers", "whitepaper"), ("/api/", "API reference"),
                      ("apireference", "API reference"), ("cloudformation", "CloudFormation reference"),
                      ("getting-started", "getting started"), ("getting_started", "getting started"),
                      ("getstarted", "getting started"), ("welcome", "overview (what is)"), ("what-is", "overview (what is)")]:
        if key in u:
            return name
    return "user guide (other)"


def load(version):
    return json.loads(Path(f"eval/results/v1set_{version}.json").read_text())["result"]


def stage(row):
    rel = row["relevant_urls"]
    pos = [i for i, u in enumerate(row["retrieved_urls"]) if u in rel]
    if not pos:
        return "not_retrieved", None
    return ("ok_top5" if pos[0] < 5 else "ranked_low"), pos[0]


if __name__ == "__main__":
    versions = sys.argv[1:] or ["v1_multi", "v2_rerank"]
    data = {v: load(v) for v in versions}
    for v, rows in data.items():
        ans = [r for r in rows if r["answerable"]]
        c = Counter(stage(r)[0] for r in ans)
        top1 = Counter(page_kind(r["retrieved_urls"][0]) for r in ans if r["retrieved_urls"])
        top5 = Counter(page_kind(u) for r in ans for u in r["retrieved_urls"][:5])
        print(f"\n## {v}  (answerable={len(ans)})")
        print("stages:", dict(c))
        print("top-1 page kinds:", dict(top1.most_common()))
        print("top-5 page kinds:", dict(top5.most_common()))
        print("relevant page kinds:", dict(Counter(page_kind(u) for r in ans for u in r["relevant_urls"]).most_common()))
    if len(versions) >= 2:
        a, b = versions[0], versions[1]
        A = {r["id"]: r for r in data[a]}
        print(f"\n## per question: {a} -> {b} (first relevant position, 0-based; - = not retrieved)")
        for r in data[b]:
            if not r["answerable"]:
                continue
            sa, pa = stage(A[r["id"]]); sb, pb = stage(r)
            if pa != pb:
                top = r["retrieved_urls"][0] if r["retrieved_urls"] else ""
                print(f"q{r['id']:>2} [{r['type']}] {'-' if pa is None else pa} -> {'-' if pb is None else pb}  "
                      f"| {b} top1: {page_kind(top)} | {r['question'][:70]}")
