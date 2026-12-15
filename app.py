"""Gradio UI for the AWS Doc Assistant (A = normal RAG).

Run on the Mac:   PYTHONPATH=src .venv/bin/python app.py          -> http://127.0.0.1:7860
Share a link:     PYTHONPATH=src .venv/bin/python app.py --share  (temporary public URL, ~72h)
Open with a question:  http://127.0.0.1:7860/?q=How+do+I+host+a+static+website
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
FEEDBACK = ROOT / "feedback" / "feedback.jsonl"
IDEAS = ROOT / "feedback" / "article_ideas.jsonl"

EXAMPLES = [
    "I'm new to AWS. Where can I store my photos and backup files online?",
    "I want to run code when a file is uploaded, without managing servers.",
    "How do I host a simple static website on AWS?",
    "Which service lets an AI answer questions from my own documents with sources?",
]

RANKING_LABELS = {
    "Fusion (search order + reranker) — recommended": "fusion",
    "Reranker only (BGE)": "rerank",
    "Search order only (official MCP)": "search",
}

# Official starting points for beginners (static; shown under every answer)
LEARN_NEXT = """**Learn next (official, free to start)**
- [AWS Skill Builder](https://skillbuilder.aws/) — free courses and labs
- [AWS Free Tier](https://aws.amazon.com/free/) — try services without paying
- [AWS Builder Center](https://builder.aws.com/) — articles and community from other builders
- [AWS Documentation](https://docs.aws.amazon.com/) — the source this assistant reads"""


def format_answer(text: str) -> str:
    """Put Service / Why / First step on their own lines, in bold."""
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
    if not state:
        return "Ask a question first.", list_ideas()
    _append(IDEAS, dict(state, note=note, time=datetime.now().isoformat(timespec="seconds")))
    return "Saved to the idea box.", list_ideas()


def list_ideas():
    if not IDEAS.exists():
        return "No ideas yet."
    rows = [json.loads(l) for l in IDEAS.read_text(encoding="utf-8").splitlines() if l.strip()]
    return "\n".join(f"- **{r['question']}** — {r.get('note') or ''} ({r['time'][:10]}, {len(r['sources'])} sources)"
                     for r in reversed(rows))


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
    with gr.Tab("Article ideas (for me)"):
        gr.Markdown("Save a Q&A that taught you something. Later, turn it into an article for AWS Builder Center.")
        note = gr.Textbox(label="Why is this interesting? (one line)")
        save = gr.Button("Save the current Q&A")
        idea_msg = gr.Markdown()
        ideas = gr.Markdown(list_ideas())

    btn.click(run, [q, ranking, beginner], [out, detail, state])
    q.submit(run, [q, ranking, beginner], [out, detail, state])
    send.click(save_feedback, [state, rating, comment], msg)
    save.click(save_idea, [state, note], [idea_msg, ideas])

    # shareable links: http://.../?q=your+question runs the question on open
    def from_url(request: gr.Request):
        q_param = (request.query_params.get("q") or "") if request else ""
        if not q_param:
            return gr.update(), gr.update(), gr.update(), None
        a, d, st = run(q_param, list(RANKING_LABELS)[0], True)
        return q_param, a, d, st

    demo.load(from_url, None, [q, out, detail, state])

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)
