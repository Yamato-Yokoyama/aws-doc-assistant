"""Gradio UI for the AWS Doc Assistant (A = normal RAG).

Run on the Mac:   .venv/bin/python app.py      -> http://127.0.0.1:7860
Share a link:     .venv/bin/python app.py --share   (temporary public URL, ~72h)
Hugging Face Spaces: this file is the entry point (app.py).

Written by Claude (2026-12-15) at Yamato's request.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import gradio as gr

from docassist.pipeline import ask

FEEDBACK = Path(__file__).parent / "feedback" / "feedback.jsonl"

EXAMPLES = [
    "I'm new to AWS. Where can I store my photos and backup files online?",
    "I want to run code when a file is uploaded, without managing servers.",
    "How do I host a simple static website on AWS?",
    "Which service lets an AI answer questions from my own documents with sources?",
]


def run(question, use_rerank):
    if not question.strip():
        return "Please type a question.", "", None
    r = ask(question, use_rerank=use_rerank)
    sources = "\n".join(f"[{i}] [{d.title}]({d.url})" for i, d in enumerate(r.used, 1))
    answer_md = f"{r.answer.text}\n\n**Sources**\n{sources}"
    detail = (
        "**Search queries (rewritten):**\n" + "\n".join(f"- {q}" for q in r.queries)
        + "\n\n**Candidates (top 10" + (", reranked" if use_rerank else ", MCP order") + "):**\n"
        + "\n".join(f"{i}. {d.title} — score {d.score:.3f}" if d.score is not None else f"{i}. {d.title}"
                    for i, d in enumerate(r.candidates[:10], 1))
        + "\n\n**Time (s):** " + ", ".join(f"{k} {v:.1f}" for k, v in r.timings.items())
    )
    state = {"question": question, "rerank": use_rerank, "answer": r.answer.text,
             "sources": [d.url for d in r.used], "queries": r.queries}
    return answer_md, detail, state


def save_feedback(state, rating, comment):
    if not state:
        return "Ask a question first."
    FEEDBACK.parent.mkdir(exist_ok=True)
    row = dict(state, rating=rating, comment=comment, time=datetime.now().isoformat(timespec="seconds"))
    with FEEDBACK.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return "Thanks! Saved."


with gr.Blocks(title="AWS Doc Assistant") as demo:
    gr.Markdown("# AWS Doc Assistant\nTell me what you want to do. I suggest AWS services and the first step, "
                "with links to the official AWS documentation.")
    q = gr.Textbox(label="What do you want to do?", lines=2)
    rr = gr.Checkbox(value=True, label="Rerank with BGE reranker (uncheck to compare with the plain search order)")
    btn = gr.Button("Ask", variant="primary")
    gr.Examples(EXAMPLES, inputs=q)
    out = gr.Markdown()
    with gr.Accordion("How it found this (queries, ranking, time)", open=False):
        detail = gr.Markdown()
    state = gr.State()
    gr.Markdown("### Was this helpful?")
    rating = gr.Radio(["👍 helpful", "😐 partly", "👎 not helpful"], label="Rating")
    comment = gr.Textbox(label="Comment (what were you looking for? what was confusing?)")
    send = gr.Button("Send feedback")
    msg = gr.Markdown()
    btn.click(run, [q, rr], [out, detail, state])
    q.submit(run, [q, rr], [out, detail, state])
    send.click(save_feedback, [state, rating, comment], msg)

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)
