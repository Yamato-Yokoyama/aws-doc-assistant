"""Swappable search backends. Every backend has the same shape: search(question, k) -> list[Doc].

Written by Claude (2026-12-16) at Yamato's request ("make the search method swappable").

| name            | what                                                | needs                                   |
|-----------------|-----------------------------------------------------|-----------------------------------------|
| mcp             | official AWS Documentation MCP search (v0)          | nothing (default)                       |
| bm25_local      | BM25 over the local corpus (eval/cache/pages.jsonl) | build_corpus.py once                    |
| tfidf_local     | TF-IDF cosine over the local corpus                 | build_corpus.py, scikit-learn           |
| dense_local     | embeddings (bge-small) over the local corpus        | build_corpus.py, sentence-transformers  |
| elasticsearch   | BM25 in Elasticsearch                               | ES_URL in .env (+ index_corpus once)    |
| opensearch      | BM25 in OpenSearch (AWS's managed search)           | OPENSEARCH_URL in .env (+ index_corpus) |
| service_graph   | any backend + graph step: add each found service's  | build_corpus.py                         |
|                 | overview page (a tiny GraphRAG: page -> service)    |                                         |

⚠️ Local corpus = pages that appeared in earlier eval runs, INCLUDING the correct pages.
Scores of *_local backends on the 43 questions are therefore optimistic (the correct page is always
in the corpus). Use them to compare ranking methods with each other, not with mcp.

Usage:
    from docassist.retrieve.backends import get_backend
    search = get_backend("bm25_local")
    docs = search("How do I host a static website?", k=10)
"""

import json
import math
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from docassist.retrieve.mcp import Doc

ROOT = Path(__file__).resolve().parents[3]
CORPUS = ROOT / "eval" / "cache" / "pages.jsonl"
TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in on for and or is are be my our i we you it can do does how what which with "
           "from that this as by at so me your their".split())


def toks(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


@lru_cache(maxsize=1)
def load_corpus() -> tuple[Doc, ...]:
    if not CORPUS.exists():
        raise FileNotFoundError(f"{CORPUS} not found: run `PYTHONPATH=src .venv/bin/python eval/build_corpus.py` first")
    docs = []
    for line in CORPUS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            docs.append(Doc(title=p["title"], url=p["url"], text=p["text"]))
    return tuple(docs)


def _summary(d: Doc, n: int = 300) -> str:
    body = re.sub(r"\s+", " ", d.text.split("\n", 3)[-1])
    return body[:n]


def _out(docs, scores, k):
    order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:k]
    return [Doc(title=docs[i].title, url=docs[i].url, text=_summary(docs[i]), score=float(scores[i])) for i in order]


# ---------- BM25 (own, ~20 lines, so the formula is visible) ----------
class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.tf = [Counter(toks(t)) for t in texts]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(len(self.len), 1)
        df = Counter(w for c in self.tf for w in c)
        n = len(self.tf)
        self.idf = {w: math.log((n - d + 0.5) / (d + 0.5) + 1) for w, d in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query):
        q = set(toks(query))
        out = []
        for c, dl in zip(self.tf, self.len):
            s = 0.0
            for w in q:
                f = c.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            out.append(s)
        return out


@lru_cache(maxsize=1)
def _bm25():
    docs = load_corpus()
    return docs, BM25([d.title + " " + d.title + " " + d.text for d in docs])  # title counted twice


def bm25_local(question: str, k: int = 10) -> list[Doc]:
    docs, index = _bm25()
    return _out(docs, index.scores(question), k)


@lru_cache(maxsize=1)
def _tfidf():
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = load_corpus()
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    m = vec.fit_transform([d.title + " " + d.text for d in docs])
    return docs, vec, m


def tfidf_local(question: str, k: int = 10) -> list[Doc]:
    docs, vec, m = _tfidf()
    scores = (m @ vec.transform([question]).T).toarray().ravel()
    return _out(docs, scores, k)


DENSE_MODEL = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def _dense():
    import numpy as np
    from sentence_transformers import SentenceTransformer

    docs = load_corpus()
    model = SentenceTransformer(DENSE_MODEL)
    cache = CORPUS.with_name(f"emb_{DENSE_MODEL.replace('/', '_')}_{len(docs)}.npy")
    if cache.exists():
        emb = np.load(cache)
    else:
        emb = model.encode([d.title + "\n" + d.text[:2000] for d in docs], normalize_embeddings=True,
                           batch_size=32, show_progress_bar=True)
        np.save(cache, emb)
    return docs, model, emb


def dense_local(question: str, k: int = 10) -> list[Doc]:
    docs, model, emb = _dense()
    q = model.encode(["Represent this sentence for searching relevant passages: " + question], normalize_embeddings=True)
    return _out(docs, (emb @ q.T).ravel(), k)


# ---------- Elasticsearch / OpenSearch (same REST API for search) ----------
INDEX = "aws-docs"


def _es_url(kind: str) -> str:
    url = os.getenv("ES_URL" if kind == "elasticsearch" else "OPENSEARCH_URL")
    if not url:
        raise RuntimeError(f"set {'ES_URL' if kind == 'elasticsearch' else 'OPENSEARCH_URL'} in .env "
                           "(e.g. http://localhost:9200 from `docker run -p 9200:9200 ...`)")
    return url.rstrip("/")


def index_corpus(kind: str = "elasticsearch"):
    """Put the local corpus into Elasticsearch / OpenSearch (run once)."""
    import httpx

    base = _es_url(kind)
    lines = []
    for i, d in enumerate(load_corpus()):
        lines.append(json.dumps({"index": {"_index": INDEX, "_id": str(i)}}))
        lines.append(json.dumps({"title": d.title, "url": d.url, "text": d.text}))
    r = httpx.post(f"{base}/_bulk?refresh=true", content="\n".join(lines) + "\n",
                   headers={"Content-Type": "application/x-ndjson"}, timeout=300)
    r.raise_for_status()
    return r.json().get("errors") is False


def _es_search(kind: str, question: str, k: int) -> list[Doc]:
    import httpx

    body = {"size": k, "query": {"multi_match": {"query": question, "fields": ["title^2", "text"]}}}
    r = httpx.post(f"{_es_url(kind)}/{INDEX}/_search", json=body, timeout=30)
    r.raise_for_status()
    return [Doc(title=h["_source"]["title"], url=h["_source"]["url"], text=h["_source"]["text"][:300], score=h["_score"])
            for h in r.json()["hits"]["hits"]]


def elasticsearch(question: str, k: int = 10) -> list[Doc]:
    return _es_search("elasticsearch", question, k)


def opensearch(question: str, k: int = 10) -> list[Doc]:
    return _es_search("opensearch", question, k)


# ---------- tiny GraphRAG: page -> service -> the service's overview page ----------
OVERVIEW = re.compile(r"(welcome|what-is|whatis|introduction|getting-started|getting_started)", re.I)


def service_of(url: str) -> str:
    """docs.aws.amazon.com/<service>/latest/... -> <service> (the graph node for the page)."""
    parts = url.split("docs.aws.amazon.com/", 1)[-1].split("/")
    return parts[0].lower() if parts and parts[0] else ""


@lru_cache(maxsize=1)
def service_overviews() -> dict[str, list[Doc]]:
    """Edges service -> overview pages, from the local corpus."""
    graph = {}
    for d in load_corpus():
        if OVERVIEW.search(d.url.rsplit("/", 1)[-1]):
            graph.setdefault(service_of(d.url), []).append(d)
    return graph


def expand_with_service_graph(docs: list[Doc], max_add: int = 3) -> list[Doc]:
    """After search: for the services of the top pages, put their overview page right after the first hit
    of that service (Step 1-B in docs/failure_report.md)."""
    graph = service_overviews()
    seen = {d.url for d in docs}
    out, added = [], 0
    for d in docs:
        out.append(d)
        if added >= max_add:
            continue
        for ov in graph.get(service_of(d.url), [])[:1]:
            if ov.url not in seen:
                out.append(Doc(title=ov.title, url=ov.url, text=_summary(ov), score=None))
                seen.add(ov.url)
                added += 1
    return out


BACKENDS = {
    "mcp": None,  # filled lazily (needs the MCP server)
    "bm25_local": bm25_local,
    "tfidf_local": tfidf_local,
    "dense_local": dense_local,
    "elasticsearch": elasticsearch,
    "opensearch": opensearch,
}


def get_backend(name: str):
    if name == "mcp":
        from docassist.retrieve import mcp
        return mcp.search
    if name.startswith("service_graph:"):
        inner = get_backend(name.split(":", 1)[1])
        return lambda q, k=10: expand_with_service_graph(inner(q, k=k))
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; choose from {list(BACKENDS)} or service_graph:<backend>")
    return BACKENDS[name]
