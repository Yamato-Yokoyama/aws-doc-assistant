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
        ranking="rerank",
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


def test_rrf_fuse_keeps_both_orders():
    from docassist.retrieve.rerank import rrf_fuse
    search = DOCS                      # lambda, s3, ec2
    rer = [DOCS[1], DOCS[0], DOCS[2]]  # s3, lambda, ec2
    out = rrf_fuse(search, rer)
    assert len(out) == 3
    assert out[-1].url == "u/ec2"      # last in both -> last
    assert {out[0].url, out[1].url} == {"u/lambda", "u/s3"}


def test_clean_title_falls_back_to_url():
    from docassist.pipeline import clean_title
    assert clean_title("Amazon S3\nmore", "u") == "Amazon S3"
    assert clean_title("import json\nimport boto3", "https://x/s3_example_serverless.html") == "s3 example serverless"


def test_beginner_prompt_and_unknown_ranking():
    import pytest
    assert "new to AWS" in build_prompt("q", DOCS, beginner=True)
    assert "new to AWS" not in build_prompt("q", DOCS)
    with pytest.raises(ValueError):
        ask("q", ranking="nope", search_fn=lambda q: ([], DOCS))


def test_app_answer_is_plain_text_without_links():
    import importlib
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    pytest = importlib.import_module("pytest")
    app = pytest.importorskip("app")  # needs gradio; skipped in CI
    out = app.format_answer("Service: S3 [1]. Why: see [x](https://evil.example/a) javascript:alert(1) "
                            "www.evil.example me@evil.example xhttps://evil.example First step: bucket [2].")
    assert "evil" not in out and "javascript" not in out
    assert "Service: S3 [1]." in out and "\n\nFirst step: bucket [2]." in out


def test_bm25_prefers_matching_doc():
    from docassist.retrieve.backends import BM25
    s = BM25(["lambda runs code without servers", "s3 stores files and photos", "ec2 virtual servers"]).scores("store photos")
    assert s.index(max(s)) == 1


def test_service_graph_adds_overview(monkeypatch):
    from docassist.retrieve import backends
    ov = Doc("What is Lambda", "https://docs.aws.amazon.com/lambda/latest/dg/welcome.html", "intro")
    monkeypatch.setattr(backends, "service_overviews", lambda: {"lambda": [ov]})
    hits = [Doc("env vars", "https://docs.aws.amazon.com/lambda/latest/dg/env.html", "x")]
    out = backends.expand_with_service_graph(hits)
    assert [d.url for d in out] == [hits[0].url, ov.url]
    assert backends.service_of(ov.url) == "lambda"


def test_get_backend_unknown():
    import pytest
    from docassist.retrieve.backends import get_backend
    with pytest.raises(ValueError):
        get_backend("nope")
