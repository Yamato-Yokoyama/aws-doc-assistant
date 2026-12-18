# AWS Doc Assistant

**"I know the name AWS, but I have no idea what it does."**
Tell this assistant what you want to do in plain words. It suggests which AWS service fits, why, and the first step — and every claim links to the official AWS documentation.

![Answer screen](docs/img/answer.png)

---

## Who it is for

**First users: people who have heard of AWS but never used it.**
This comes from real conversations in our AWS student builder group in Tübingen and in my computational linguistics program:

- "I know the name AWS, but I don't know what it actually does."
- Students who *know about* cloud services but have never touched one, and don't know where to start.

Their problem is not a lack of documentation — AWS has a huge amount. The problem is that they don't know **which service** to look for, so search by service name doesn't work for them.

Later users (planned, not built yet):
- **People who want to spread AWS** (like me as a student group organizer): which questions do beginners actually ask?
- **Builders who want to go deeper**: hand them over to AWS Builder Center / Skill Builder instead of keeping them here.

## What you can do (user view)

| Feature | What it does |
|---|---|
| Ask in plain words | "I want to run code when a file is uploaded" → **Service / Why / First step**, with numbered sources |
| Beginner mode (on by default) | AWS terms are explained in plain words the first time ("serverless (runs code without managing servers)") |
| Learn next | Official free starting points: Skill Builder, Free Tier, Builder Center, Docs |
| How it found this | The rewritten search queries, the ranked candidate pages, and the time per step |
| Feedback | 👍 / 😐 / 👎 + comment, saved for improving the system |
| Share a question as a link | `http://<host>/?q=How+do+I+host+a+static+website` opens with the question filled in |
| Article idea box (maintainer only, `--admin`) | Save a Q&A that taught something → later turn it into an AWS Builder Center article |

## How it works (developer view)

```
question
  → LLM rewrites it into 3 search queries (service names / plain words / keywords)
  → official AWS Documentation MCP server: search each query (max 10 results each), merge, drop duplicates
  → ranking: search order (default) | cross-encoder reranker (BAAI/bge-reranker-base) | fusion of both
  → read the top 3 pages' body text (MCP read_documentation)
  → LLM answers ONLY from those pages, citing [n]; otherwise "NOT FOUND in the given documents"
```

| File | Role |
|---|---|
| `src/docassist/retrieve/mcp.py` | Search and read pages through the official AWS Documentation MCP server |
| `src/docassist/retrieve/rewrite.py` | One rewrite (v0_rewrite) and three rewrites + merge (v1_multi) |
| `src/docassist/retrieve/rerank.py` | Cross-encoder reranker, Reciprocal Rank Fusion |
| `src/docassist/generate/answer.py` | Prompt with numbered docs, citation parsing, LLM backends (Gemini / Groq / HF) |
| `src/docassist/pipeline.py` | `ask()`: the whole path, timed per step |
| `app.py` | Gradio UI |
| `eval/` | 43-question benchmark, eval runner, failure analysis |
| `tests/` | Offline unit tests (no network, no model download) — run in GitHub Actions |

## Results so far

Benchmark: 43 questions I wrote (38 answerable, 5 unanswerable), types *which_service* and *how_to*, some with negation ("without managing servers"). Metric: is the right documentation page in the top 5 (Recall@5) and how high (nDCG@5).

| Version | What changed | Recall@5 | nDCG@5 | Right page anywhere in candidates |
|---|---|---|---|---|
| v0_mcp | question → MCP search as is | 0.368 | 0.301 | 0.500 |
| v0_rewrite | LLM adds likely service names | 0.579 | 0.410 | 0.711 |
| v1_multi | 3 rewrites, merged | **0.605** | **0.436** | 0.803 |
| v2_rerank | + off-the-shelf BGE reranker | 0.289 | 0.179 | 0.829 |
| v2_fusion | fusion of search order and reranker | 0.553 | 0.348 | 0.829 |

**The interesting failure:** an off-the-shelf reranker made ranking much *worse* (0.605 → 0.289). Fusion helps *how-to* questions (0.667 → 0.733) but hurts *which-service* questions (0.565 → 0.435): tested hypotheses show the losses come from pages the search already ranked #1–2 (p = 0.001), and long questions lose more; "overview pages get pushed down" was *not* supported. What failed at each step, why, and the options to fix it: **[docs/failure_report.md](docs/failure_report.md)**. The demo therefore uses the search order by default.

## What I brought from my courses (why it is built this way)

This project is where I apply what I studied this semester (B.A. Computational Linguistics, Tübingen).

**Alignment in Generative AI — my presentation on retrieval that breaks constraints (NOT / AND)**
- *QUEST* (Malaviya et al., 2023): with AND-queries, retrievers often satisfy only one condition; first-stage Recall@100 was 0.48 and AND-query F1 0.09. → Questions like "run code **without** managing servers" are in my benchmark on purpose.
- *Amazon negation search* (WWW 2023): a two-stage fix (detect the negation, then filter) helped "without" queries but not every negation word. → The industry pattern is "retrieve fast, then check" — the same two stages used here.
- **Dual encoder vs. cross-encoder**: the dual encoder is fast but only measures similarity; the cross-encoder reads question and document together, so it is used only for re-ordering a short list. → `rerank.py`.
- My takeaway, *retrieve together, check separately*, is the plan for the constraint layer (below).

**Computing Emotions — understanding what a model's representation captures**
- Comparing hand-made features (MFCC) with learned embeddings (emotion2vec) taught me to ask *what the vector actually encodes* before trusting it. → Same question for the reranker: it rewards word overlap, which is why code-example pages win (see the failure report).

**Epistemic grounding — where does a claim come from?**
- Every sentence must cite a numbered source, and the model must say "NOT FOUND" instead of guessing. _(Course/paper reference: to be added by Yamato.)_

**Text indexing and search / recommendation**
- Query rewriting, merging result lists, Reciprocal Rank Fusion; "learn next" links as the first, simple step toward recommendation.

## Roadmap

1. **Feedback from first users** (AWS student builder group meetup, 2026-12-16) → fix what confused them.
2. **Fine-tune the reranker** on (question, correct page) pairs → compare with the off-the-shelf model (v3).
3. **Constraint layer (NOT / AND)**: split the question into conditions and check each candidate per condition — measure before/after on the negation questions.
4. **Agentic RAG** on top of the same steps (rewrite, search, read as tools; retry when evidence is weak) → compare with the plain pipeline on the same benchmark.
5. **Hand-off to AWS Builder Center / Skill Builder** for deeper learners; **article generator** from the idea box.
6. **Deploy**: Hugging Face Spaces (demo) → AWS (Bedrock / Lambda) later.

## Run it

**Use your own API keys.** I run this with free-tier keys of my own; they are not in this repository.
- Gemini (main): get a free key at Google AI Studio → `GEMINI_API_KEY`
- Groq (backup, used when Gemini hits its free limit): get a free key at console.groq.com → `GROQ_API_KEY`
- Put them in your own `.env` (copy `.env.example`). One key is enough; with both, the app switches to Groq automatically.
- To stay free, do not add a credit card / billing to these accounts: then hitting the limit only stops the app ("try again later"), it never charges you.


```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env            # add GEMINI_API_KEY (or GROQ_API_KEY)
PYTHONPATH=src .venv/bin/python app.py            # http://127.0.0.1:7860
PYTHONPATH=src .venv/bin/python -m pytest -q      # offline tests
PYTHONPATH=src .venv/bin/python eval/run_eval_v1.py v1_multi v2_fusion   # benchmark
.venv/bin/python eval/analyze_failures.py v1_multi v2_rerank             # where it fails
```

The first run downloads the reranker (~1 GB). One question takes about 20 s (search 11 s, rerank 1 s, read 2 s, answer 5 s).

## Resume bullets (XYZ)

- Built a beginner-facing AWS documentation assistant (Python, MCP, Gradio) that answers "which service, why, first step" with cited official pages, for students who know AWS only by name.
- Raised Recall@5 from 0.37 to 0.61 on a 43-question benchmark I built, by generating three LLM query rewrites and merging the results of the official AWS Documentation MCP search.
- Found that an off-the-shelf cross-encoder reranker lowered Recall@5 from 0.61 to 0.29, and traced the cause with a per-question, per-page-type failure analysis and 11 automatically tested linguistic / system hypotheses (e.g. a ceiling effect, p = 0.001).
- _(after 12-16)_ Collected feedback from first users at an AWS student builder group meetup and changed … based on it.
- _(planned)_ Will fine-tune the reranker on question–page pairs and report the change against the off-the-shelf model.
