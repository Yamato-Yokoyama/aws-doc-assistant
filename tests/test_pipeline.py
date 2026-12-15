"""Offline tests (no network, no model download). Run: .venv/bin/python -m pytest -q
Written by Claude (2026-12-15)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from docassist.generate.answer import Answer, build_prompt, cited_urls
from docassist.pipeline import ask
from docassist.retrieve.mcp import Doc
from docassist.retrieve.rerank import rerank
from run_eval import ndcg_at_k, recall_at_k

DOCS = [Doc("Lambda", "u/lambda", "run code"), Doc("S3", "u/s3", "store files"), Doc("EC2", "u/ec2", "servers")]


class FakeModel:
    """Scores = how many question words appear in the doc text."""
    def predict(self, pairs):
        return [sum(w in d.lower() for w in q.lower().split()) for q, d in pairs]


def test_rerank_orders_by_score():
    out = rerank("store files", DOCS, model=FakeModel())
    assert out[0].url == "u/s3"
    assert [d.score for d in out] == sorted([d.score for d in out], reverse=True)


def test_rerank_top_n_and_empty():
    assert len(rerank("x", DOCS, top_n=2, model=FakeModel())) == 2
    assert rerank("x", [], model=FakeModel()) == []


def test_cited_urls_in_order_no_duplicates_ignores_out_of_range():
    text = "Use S3 [2]. Also [1] and [2] again, not [9]."
    assert cited_urls(text, DOCS) == ["u/s3", "u/lambda"]


def test_prompt_numbers_docs():
    p = build_prompt("q?", DOCS)
    assert "[1] Lambda" in p and "[3] EC2" in p and "q?" in p


def test_ask_wires_steps_with_fakes():
    r = ask(
        "store files",
        search_fn=lambda q: (["q1"], DOCS),
        read_fn=lambda urls: [f"BODY {u}" for u in urls],
        rerank_model=FakeModel(),
        answer_fn=lambda q, docs: Answer(text="S3 [1]", sources=[docs[0].url]),
        top_pages=2,
    )
    assert r.used[0].url == "u/s3" and r.used[0].text == "BODY u/s3"
    assert len(r.used) == 2
    assert r.answer.sources == ["u/s3"]
    assert set(r.timings) == {"search", "rerank", "read", "answer"}


def test_ask_without_rerank_keeps_search_order():
    r = ask("store files", use_rerank=False, search_fn=lambda q: ([], DOCS),
            read_fn=lambda urls: [""] * len(urls), answer_fn=lambda q, d: Answer("", []))
    assert [d.url for d in r.used] == ["u/lambda", "u/s3", "u/ec2"]
    assert r.used[0].text == "run code"  # empty body -> keeps summary


def test_metrics():
    assert recall_at_k(["a", "b"], ["b"], 1) == 0
    assert recall_at_k(["a", "b"], ["b"], 2) == 1
    assert ndcg_at_k(["b"], ["b"], 5) == 1


def test_cited_urls_grouped_brackets():
    assert cited_urls("S3 [1, 2] and [3]", DOCS) == ["u/lambda", "u/s3", "u/ec2"]
