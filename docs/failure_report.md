# Failure report: what failed at each step, why, and options to fix it

Written 2026-12-16 (Claude, at Yamato's request) from the 43-question benchmark (`eval/questions_v1.jsonl`, 38 answerable).
Re-create the numbers: `.venv/bin/python eval/analyze_failures.py v1_multi v2_rerank` (and `v2_fusion`).
Raw outputs: `eval/results/v1set_*.json`, `eval/results/analysis_*.txt` (git-ignored, local).

## Summary

| Version | Recall@5 | nDCG@5 | which_service R@5 | how_to R@5 | negation R@5 |
|---|---|---|---|---|---|
| v1_multi (search order) | **0.605** | **0.436** | **0.565** | 0.667 | 0.455 |
| v2_rerank (BGE only) | 0.289 | 0.179 | 0.130 | 0.533 | 0.364 |
| v2_fusion (RRF of both) | 0.553 | 0.348 | 0.435 | **0.733** | 0.455 |

Where the first correct page ended up (v1_multi): top 5 = 23, in candidates but below 5 = 8, **not in candidates = 7**.

⚠️ **Caveat — noise:** the LLM rewrites are not identical between runs (earlier runs on 11-22 moved by about 0.1). Candidate sets differ a little between versions (Recall@all 0.803 vs 0.829). Small differences (±0.05) may be noise; the reranker drop (0.605 → 0.289) is far beyond that.

---

## Step 1 — Rewrite (LLM turns the question into 3 search queries)

**What failed:** for 7 questions the correct page never appeared in the candidates. Mostly *which_service* questions for beginners whose correct page is the service's overview page ("Welcome", "What is …").
Examples: q1/q31 "store my photos, videos, and backup files online" → correct page `AmazonS3/…/Welcome.html`; q2/q32 "run code when a file arrives, without managing servers" → `lambda/…/welcome.html`.

**Why (hypothesis):** the rewrites guess the right service ("Amazon S3", "AWS Lambda") but add task words ("backup", "event-driven", "Glacier"), so search returns specific feature pages instead of the overview page. The search engine has no idea the user is a beginner.

**Options:**
- A. Add one more query per guessed service: "What is <service>" (cheap, direct).
- B. Always add the overview page of each guessed service to the candidates (rule-based, no extra search).
- C. Tell the rewrite prompt the user is a beginner, so one query asks for an introduction.

## Step 2 — Search (official AWS Documentation MCP)

**What failed:** at most 10 results per query; candidates are only what this search engine returns.
**Why:** a limit of the official MCP search (seen on 11-21: k=10 and k=20 gave the same results).
**Options:**
- A. More queries (done in v1_multi: Recall@all 0.50 → 0.80).
- B. Own index (BM25 + embeddings) over a crawled set of AWS docs as a second source → hybrid search.
- C. Follow links from the found pages (e.g. a feature page → its service overview).

## Step 3 — Ranking (reranker)

**What failed:** the off-the-shelf cross-encoder (`BAAI/bge-reranker-base`) dropped Recall@5 from 0.605 to 0.289. It helped some how-to questions (q7, q18, q19, q23, q27 moved up) but pushed overview pages down (q5: 1 → 15, q13: 4 → 21, q35: 1 → 22).

**Why — tested hypotheses** (auto-generated details: [hypotheses_report.md](hypotheses_report.md), script `eval/hypotheses.py`):
- ✅ **Ceiling effect (C3, p = 0.001):** the losses come from questions the search already had at #1–2. The reranker does not keep what was already right.
- ✅ **Question length (L6):** inside that group, longer questions lose more (p ≈ 0.05).
- ❌ Question word (how / which), negation, beginner framing, personal noise: no clear difference for the reranker alone. (With fusion, which-service questions still get worse on average: 0.565 → 0.435.)
- ❌ **"Overview pages get pushed down" (C1): not supported** by the per-question test (my first explanation went too far). What *is* true descriptively: the reranker's top 5 contains more code examples (17 → 21), prescriptive guidance (3 → 9) and whitepapers (5 → 9).
- ⚠️ Statement vs. question (L2) cannot be tested: all 43 questions end with "?". → add "I want to …" questions to the benchmark.
- Other likely causes, not tested yet:
- The reranker only sees the title + a one-line summary from MCP, not the page body; titles are sometimes code.
- It was trained on general web search (MS MARCO–style), not "which AWS service fits my goal".
- Matches the Alignment literature: cross-encoders judge *relevance of the text*, not *what kind of page the user needs*.
- New hypotheses can be proposed by an LLM (`eval/llm_hypotheses.py` → docs/llm_hypotheses.md) and must then be added to `hypotheses.py` and tested.

**Options:**
- A. **Route by question type**: fusion for how-to (0.733), search order for which-service (0.565). Needs a small question-type classifier (LLM or rules).
- B. **Fine-tune the reranker** on (question, correct page) pairs from AWS docs — the planned v3. Also teaches "beginner question → overview page".
- C. Give the reranker better input: the first paragraph of the page body instead of the MCP one-liner (slower: one read per candidate).
- D. Page-type prior: small penalty for code-example / API reference pages when the question is a beginner question.
- E. Try another reranker (e.g. bge-reranker-v2-m3) — quick, but does not fix the root cause.

## Step 4 — Read pages

**Status:** works (about 2 s for 3 pages, first 4,000 characters). Not evaluated yet.
**Risk:** the first 4,000 characters can be navigation or a code block. **Option:** cut by headings; keep the section that matches the query.

## Step 5 — Answer

**What failed (seen in the UI, not measured yet):** when ranking puts code-example pages on top, the answer cites them; beginners get a "first step" that starts with code.
**Why:** the answer can only be as good as the 3 pages it gets.
**Options:**
- A. Measure it: answer-level metrics (cites a correct page? says NOT FOUND on the 5 unanswerable questions?).
- B. Prefer overview / getting-started pages for the answer in beginner mode.
- C. Collect user ratings (feedback in the UI) as a second signal.

---

## Decision for 2026-12-16

- The demo uses **search order** (best overall); fusion and reranker stay selectable for comparison.
- Next experiments, in order: Step 3-A (routing, cheap) → Step 1-A (What is <service>) → Step 3-B (fine-tuning, v3).
