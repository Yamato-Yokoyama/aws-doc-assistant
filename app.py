"""Gradio UI for the AWS Doc Assistant (A = normal RAG).

Run on the Mac:   PYTHONPATH=src .venv/bin/python app.py          -> http://127.0.0.1:7860
Share a link:     PYTHONPATH=src .venv/bin/python app.py --share  (temporary public URL, ~72h)
Open with a question:  http://127.0.0.1:7860/?q=How+do+I+host+a+static+website  (fills the box only)
Maintainer:       add --admin to show the "Article ideas" tab (never on a public demo)
Hugging Face Spaces: this file is the entry point (app.py).

Written by Claude (2026-12-15/16) at Yamato's request.
Tabs:
  - Ask: answer with sources, beginner mode, "learn next" links, feedback
  - Article ideas (for Yamato): saved Q&As to turn into Builder Center articles later
"""

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import gradio as gr

from docassist.pipeline import ask

ROOT = Path(__file__).parent
# The idea box is for the maintainer only: shown only with --admin (run locally). Public demos never show it.
ADMIN = "--admin" in sys.argv
FEEDBACK = ROOT / "feedback" / "feedback.jsonl"
IDEAS = ROOT / "feedback" / "article_ideas.jsonl"

EXAMPLES = [
    "I'm new to AWS. Where can I store my photos and backup files online?",
    "I want to run code when a file is uploaded, without managing servers.",
    "How do I host a simple static website on AWS?",
    "Which service lets an AI answer questions from my own documents with sources?",
]

# Order = default first. 12-16 eval (Recall@5): search 0.605 > fusion 0.553 > rerank 0.289 -> docs/failure_report.md
RANKING_LABELS = {
    "Search order (official MCP) — best so far": "search",
    "Fusion (search order + reranker) — better for how-to questions": "fusion",
    "Reranker only (BGE)": "rerank",
}

# Official starting points for beginners (static; shown under every answer)
LEARN_NEXT = """**Learn next (official, free to start)**
- [AWS Skill Builder](https://skillbuilder.aws/) — free courses and labs
- [AWS Free Tier](https://aws.amazon.com/free/) — try services without paying
- [AWS Builder Center](https://builder.aws.com/) — articles and community from other builders
- [AWS Documentation](https://docs.aws.amazon.com/) — the source this assistant reads"""


ALLOWED_HOSTS = ("aws.amazon.com", "amazon.com", "skillbuilder.aws", "builder.aws.com")


def _allowed(url: str) -> bool:
    from urllib.parse import urlparse
    u = urlparse(url)
    host = (u.hostname or "").lower()
    return u.scheme == "https" and any(host == h or host.endswith("." + h) for h in ALLOWED_HOSTS)


def strip_links(text: str) -> str:
    """LLM output never carries its own links: sources are listed separately by the app.

    - Markdown links / images / reference definitions -> plain text (no regex allowlist to bypass)
    - raw HTML tags removed
    - bare URLs kept only for AWS hosts (https); others replaced by "[link removed]"
    """
    text = re.sub(r"<[^>]*>", "", text)
    text = re.sub(r"(?m)^\s*\[[^\]]*\]:.*$", "", text)                   # reference definitions
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)              # inline links / images
    text = text.replace("[", "\\[").replace("]", "\\]")              # no new link syntax survives
    return re.sub(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://\S+", lambda m: m.group(0) if _allowed(m.group(0)) else "[link removed]", text)


def format_answer(text: str) -> str:
    """Put Service / Why / First step on their own lines, in bold. Links to non-AWS sites are removed."""
    text = strip_links(text)
    for label in ("Service:", "Why:", "First step:"):
        text = re.sub(rf"\s*{re.escape(label)}", f"\n\n**{label}**", text)
    return text.strip()


def run(question, ranking_label, beginner):
    if not question or not question.strip():
        return "Please type a question.", "", None
    ranking = RANKING_LABELS.get(ranking_label, "fusion")
    r = ask(question, ranking=ranking, beginner=beginner)
    sources = "\n".join(f"{i}. [{d.title}]({d.url})" for i, d in enumerate(r.used, 1))
    answer_md = f"{format_answer(r.answer.text)}\n\n**Sources** (numbers match [n] above)\n{sources}\n\n---\n{LEARN_NEXT}"
    detail = (
        "**Search queries (rewritten by the LLM):**\n" + "\n".join(f"- {q}" for q in r.queries)
        + f"\n\n**Candidates: {len(r.candidates)} pages, ranking = {ranking}. Top 10:**\n"
        + "\n".join(f"{i}. {d.url}" + (f" — score {d.score:.4f}" if d.score is not None else "")
                    for i, d in enumerate(r.candidates[:10], 1))
        + "\n\n**Time (s):** " + ", ".join(f"{k} {v:.1f}" for k, v in r.timings.items())
    )
    state = {"question": question, "ranking": ranking, "beginner": beginner, "answer": r.answer.text,
             "sources": [d.url for d in r.used], "queries": r.queries}
    return answer_md, detail, state


def _append(path: Path, row: dict):
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_feedback(state, rating, comment):
    if not state:
        return "Ask a question first."
    _append(FEEDBACK, dict(state, rating=rating, comment=comment, time=datetime.now().isoformat(timespec="seconds")))
    return "Thanks! Saved."


def save_idea(state, note):
    if not ADMIN:
        return "Not available.", []
    if not state:
        return "Ask a question first.", list_ideas()
    _append(IDEAS, dict(state, note=note, time=datetime.now().isoformat(timespec="seconds")))
    return "Saved to the idea box.", list_ideas()


def list_ideas():
    """Rows for a table (plain cells, no Markdown rendering of user text)."""
    if not IDEAS.exists():
        return []
    rows = [json.loads(l) for l in IDEAS.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [[r["time"][:10], r["question"], r.get("note") or "", len(r["sources"])] for r in reversed(rows)]


with gr.Blocks(title="AWS Doc Assistant") as demo:
    gr.Markdown("# AWS Doc Assistant\nNew to AWS? Tell me **what you want to do** in plain words. "
                "I suggest which AWS service fits, why, and the first step — with links to the official AWS documentation.")
    state = gr.State()
    with gr.Tab("Ask"):
        q = gr.Textbox(label="What do you want to do?", lines=2)
        with gr.Row():
            beginner = gr.Checkbox(value=True, label="Beginner mode (explain AWS terms in plain words)")
            ranking = gr.Dropdown(list(RANKING_LABELS), value=list(RANKING_LABELS)[0], label="Ranking (for comparing)")
        btn = gr.Button("Ask", variant="primary")
        gr.Examples(EXAMPLES, inputs=q)
        out = gr.Markdown()
        with gr.Accordion("How it found this (queries, ranking, time)", open=False):
            detail = gr.Markdown()
        gr.Markdown("### Was this helpful?")
        rating = gr.Radio(["👍 helpful", "😐 partly", "👎 not helpful"], label="Rating")
        comment = gr.Textbox(label="Comment (what were you looking for? what was confusing?)")
        send = gr.Button("Send feedback")
        msg = gr.Markdown()
    with gr.Tab("Article ideas (for me)", visible=ADMIN):
        gr.Markdown("Save a Q&A that taught you something. Later, turn it into an article for AWS Builder Center.")
        note = gr.Textbox(label="Why is this interesting? (one line)")
        save = gr.Button("Save the current Q&A")
        idea_msg = gr.Markdown()
        ideas = gr.Dataframe(list_ideas() if ADMIN else [], headers=["date", "question", "note", "sources"],
                             interactive=False)

    btn.click(run, [q, ranking, beginner], [out, detail, state])
    q.submit(run, [q, ranking, beginner], [out, detail, state])
    send.click(save_feedback, [state, rating, comment], msg)
    save.click(save_idea, [state, note], [idea_msg, ideas])

    # shareable links: http://.../?q=your+question only FILLS the box; the user still clicks Ask
    # (a link must not make the app run and show an answer the user did not ask for)
    def from_url(request: gr.Request):
        q_param = (request.query_params.get("q") or "")[:500] if request else ""
        return q_param or gr.update()

    demo.load(from_url, None, q)

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)
