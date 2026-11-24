"""Compare repeated runs of v0_rewrite (same settings, e.g. temperature=0).

Shows, per question, whether the rewritten query and recall@k stayed the same.
Usage: python eval/compare_runs.py            (all v0_rewrite_run*.json)
Written by Claude (2026-11-22) at Yamato's request.
"""

import json
from pathlib import Path

files = sorted(Path("eval/results").glob("v0_rewrite_run*.json"))
if len(files) < 2:
    print(f"need 2+ runs, found {len(files)}")
    raise SystemExit

runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
print("runs:", [f.name for f in files])
print("mean recall:", [round(r["mean_recall"], 3) for r in runs])

same_q = 0
for rows in zip(*[r["result"] for r in runs]):
    queries = [row.get("query") for row in rows]
    recalls = [row["recall@k"] for row in rows]
    q_same = len(set(queries)) == 1
    same_q += q_same
    mark = "same" if q_same else "DIFF"
    print(f"\n[{rows[0]['id']}] query {mark}  recall {recalls}")
    if not q_same:
        for f, q in zip(files, queries):
            print(f"   {f.stem}: {q}")

print(f"\nquery identical in {same_q}/{len(runs[0]['result'])} questions")
