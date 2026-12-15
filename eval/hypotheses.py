"""Why does ranking change? Test several hypotheses automatically — linguistic and computer-science side.

Written by Claude (2026-12-16) at Yamato's request.
Usage:
    .venv/bin/python eval/hypotheses.py                      # base=v1_multi, compare=v2_rerank v2_fusion
    .venv/bin/python eval/hypotheses.py v1_multi v2_fusion   # base, then one or more compared versions
Inputs:  eval/results/v1set_<version>.json, eval/cache/pages.jsonl (optional: word-overlap hypotheses)
Outputs: docs/hypotheses_report.md (committed), eval/results/question_features.csv (local)

Per question we compute the reciprocal rank of the first correct page, RR = 1/(position+1), 0 if missing,
and the change dRR = RR(compared) - RR(base). A hypothesis splits the questions into groups by a feature
and asks: is dRR different between the groups? p-value: permutation test on the difference of means
(10,000 shuffles). With 38 questions, treat p < 0.05 as "supported", p < 0.2 as "hint", else "not supported".

Add a hypothesis: write a function feature(row) -> group label, and add it to HYPOTHESES.
"""

import csv
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_failures import page_kind  # noqa: E402

CORPUS = Path("eval/cache/pages.jsonl")
REPORT = Path("docs/hypotheses_report.md")
TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in on for and or is are be my our i we you it can do does how what which with "
           "from that this as by at so me your their so".split())


def toks(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


# ---------- corpus statistics for TF-IDF / BM25 overlap ----------
def load_corpus():
    if not CORPUS.exists():
        return {}
    pages = {}
    for line in CORPUS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            pages[p["url"]] = p
    return pages


class Overlap:
    """Question–page word overlap with corpus statistics (IDF from the cached pages)."""

    def __init__(self, pages):
        self.pages = pages
        self.tf = {u: Counter(toks(p["title"] + " " + p["text"])) for u, p in pages.items()}
        df = Counter()
        for c in self.tf.values():
            df.update(c.keys())
        n = max(len(self.tf), 1)
        self.idf = {w: math.log((n - d + 0.5) / (d + 0.5) + 1) for w, d in df.items()}
        self.avg_len = sum(sum(c.values()) for c in self.tf.values()) / n if self.tf else 1

    def tfidf_cos(self, q: str, url: str) -> float | None:
        if url not in self.tf:
            return None
        qv = Counter(toks(q))
        dv = self.tf[url]
        num = sum(qv[w] * dv[w] * self.idf.get(w, 0) ** 2 for w in qv)
        qn = math.sqrt(sum((c * self.idf.get(w, 0)) ** 2 for w, c in qv.items()))
        dn = math.sqrt(sum((c * self.idf.get(w, 0)) ** 2 for w, c in dv.items()))
        return num / (qn * dn) if qn and dn else 0.0

    def bm25(self, q: str, url: str, k1=1.2, b=0.75) -> float | None:
        if url not in self.tf:
            return None
        dv = self.tf[url]
        dl = sum(dv.values())
        s = 0.0
        for w in set(toks(q)):
            f = dv[w]
            if f:
                s += self.idf.get(w, 0) * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avg_len))
        return s

    def coverage(self, q: str, url: str) -> float | None:
        """Share of the question's content words that appear in the page."""
        if url not in self.tf:
            return None
        qs = set(toks(q))
        return sum(1 for w in qs if self.tf[url][w]) / len(qs) if qs else 0.0


# ---------- features (each returns a group label) ----------
NEG = re.compile(r"\b(without|not|no|never|don't|doesn't|instead of|except|avoid)\b", re.I)
BEGINNER = re.compile(r"\b(new to|beginner|first time|i'm new|never used)\b", re.I)
PERSONAL = re.compile(r"\b(my|our)\s+(band|club|sister|roommate|thesis|football|part-time|family|friend)", re.I)


FUNC = set("and or not no nor but with without of to for in on by from than if when so that which".split())


def wh_word(q: str) -> str:
    m = re.search(r"\b(which|how|what|where|can|is|does)\b", q.lower())
    return m.group(1) if m else "none (statement)"


def ends_with_qmark(q: str) -> str:
    return "ends with ?" if q.strip().endswith("?") else "no ?"


def median_split(values, row_value):
    vals = sorted(v for v in values if v is not None)
    if row_value is None or not vals:
        return "unknown"
    med = vals[len(vals) // 2]
    return "high" if row_value >= med else "low"


def rr(row) -> float:
    rel = row["relevant_urls"]
    for i, u in enumerate(row["retrieved_urls"]):
        if u in rel:
            return 1 / (i + 1)
    return 0.0


def first_pos(row):
    rel = row["relevant_urls"]
    return next((i for i, u in enumerate(row["retrieved_urls"]) if u in rel), None)


# ---------- statistics ----------
def perm_test(a, b, n=10000, seed=0):
    if len(a) < 2 or len(b) < 2:
        return None
    rnd = random.Random(seed)
    obs = abs(sum(a) / len(a) - sum(b) / len(b))
    pool = a + b
    hit = 0
    for _ in range(n):
        rnd.shuffle(pool)
        x, y = pool[: len(a)], pool[len(a):]
        if abs(sum(x) / len(x) - sum(y) / len(y)) >= obs - 1e-12:
            hit += 1
    return (hit + 1) / (n + 1)


def verdict(p):
    if p is None:
        return "too few"
    return "supported" if p < 0.05 else ("hint" if p < 0.2 else "not supported")


# ---------- hypotheses ----------
# (id, side, claim, feature name)
HYPOTHESES = [
    ("L1", "linguistic", "The question word matters: reranking helps 'how' questions and hurts 'which' questions "
     "(a 'how' question names the action, so question and page fit together like puzzle pieces; "
     "a 'which' question asks to choose among services, so the page that fits is a general overview)", "wh"),
    ("L2", "linguistic", "Questions written as statements ('I want to ...') behave differently from real questions ('...?')", "qmark"),
    ("L3", "linguistic", "Negation ('without', 'not') confuses the reranker (Alignment: QUEST / NevIR)", "negation"),
    ("L4", "linguistic", "Beginner framing ('I'm new to AWS') pulls the reranker toward introductions of the wrong kind", "beginner"),
    ("L5", "linguistic", "Personal noise ('my band's photos') hurts: content words that are not about AWS", "personal"),
    ("L6", "linguistic", "Long questions are harder for the reranker (more words to match)", "length"),
    ("L7", "linguistic", "Low word overlap (TF-IDF) between question and correct page -> reranker cannot see the fit", "tfidf"),
    ("L8", "linguistic", "Low BM25 score of the correct page -> lexical matching (and the reranker) miss it", "bm25"),
    ("L9", "linguistic", "Many function words (and, or, not, with, without, ...) -> TF-IDF/BM25 treat them as weightless, "
     "so the logic of the question is lost (teacher's feedback on the Alignment talk, 12-14)", "funcw"),
    ("C1", "computer science", "The kind of correct page matters: overview pages get pushed down", "rel_kind"),
    ("C2", "computer science", "More candidates -> more distractors -> reranker errors", "n_cand"),
    ("C3", "computer science", "The search engine already had it at the top: reranking can only lose there (ceiling effect)", "base_top"),
]


def build_rows(base, comp, ov):
    B = {r["id"]: r for r in base}
    rows = []
    for r in comp:
        if not r["answerable"]:
            continue
        b = B[r["id"]]
        q = r["question"]
        rel = r["relevant_urls"][0]
        rows.append({
            "id": r["id"], "question": q, "type": r["type"],
            "wh": wh_word(q), "qmark": ends_with_qmark(q),
            "negation": "negation" if NEG.search(q) else "no negation",
            "beginner": "beginner framing" if BEGINNER.search(q) else "no",
            "personal": "personal noise" if (PERSONAL.search(q) or r.get("noise")) else "no",
            "len": len(toks(q)),
            "funcw_v": sum(1 for w in re.findall(r"[a-z']+", q.lower()) if w in FUNC) / max(len(q.split()), 1),
            "tfidf_v": ov.tfidf_cos(q, rel) if ov else None,
            "bm25_v": ov.bm25(q, rel) if ov else None,
            "coverage": ov.coverage(q, rel) if ov else None,
            "rel_kind": page_kind(rel),
            "n_cand_v": len(r["retrieved_urls"]),
            "base_pos": first_pos(b), "comp_pos": first_pos(r),
            "base_rr": rr(b), "comp_rr": rr(r), "d_rr": rr(r) - rr(b),
            "comp_top1_kind": page_kind(r["retrieved_urls"][0]) if r["retrieved_urls"] else "",
        })
    # median splits need all rows
    for key, src in [("funcw", "funcw_v"), ("length", "len"), ("tfidf", "tfidf_v"), ("bm25", "bm25_v"), ("n_cand", "n_cand_v")]:
        vals = [x[src] for x in rows]
        for x in rows:
            x[key] = median_split(vals, x[src])
    for x in rows:
        x["base_top"] = "base had it at #1-2" if x["base_pos"] is not None and x["base_pos"] < 2 else "base lower / missing"
        x["rel_kind"] = "overview / getting started" if x["rel_kind"] in ("overview (what is)", "getting started") else "specific user-guide page"
    return rows


def test(rows, feature):
    groups = {}
    for x in rows:
        groups.setdefault(x[feature], []).append(x["d_rr"])
    out = {g: (len(v), sum(v) / len(v)) for g, v in groups.items()}
    p = None
    if len(groups) >= 2:
        # largest group vs the rest
        big = max(groups, key=lambda g: len(groups[g]))
        rest = [d for g, v in groups.items() if g != big for d in v]
        p = perm_test(groups[big], rest)
    return out, p


def failure_reasons(x, results):
    """Hypotheses that apply to one failed question (supported or hint, and the question is in the worse group)."""
    reasons = []
    for hid, _, claim, feat in HYPOTHESES:
        groups, p, v = results[hid]
        if v not in ("supported", "hint") or len(groups) < 2:
            continue
        worst = min(groups, key=lambda g: groups[g][1])
        if x[feat] == worst:
            reasons.append(f"{hid} ({feat} = {worst})")
    return reasons


def main():
    args = sys.argv[1:]
    base_v = args[0] if args else "v1_multi"
    comps = args[1:] or ["v2_rerank", "v2_fusion"]
    pages = load_corpus()
    ov = Overlap(pages) if pages else None
    base = json.loads(Path(f"eval/results/v1set_{base_v}.json").read_text())["result"]
    lines = ["# Hypotheses report (auto-generated)", "",
             f"Generated by `eval/hypotheses.py`. Base = **{base_v}**. Corpus pages for overlap: {len(pages)}.",
             "dRR = change in reciprocal rank of the first correct page (compared − base). Negative = ranking got worse.",
             "p = permutation test, largest group vs the rest. 38 questions only: read 'hint' as 'worth a bigger test'.", ""]
    all_rows = []
    for comp_v in comps:
        comp = json.loads(Path(f"eval/results/v1set_{comp_v}.json").read_text())["result"]
        rows = build_rows(base, comp, ov)
        all_rows += [dict(x, compared=comp_v) for x in rows]
        results = {}
        lines += [f"## {base_v} → {comp_v}", "", f"Mean dRR over {len(rows)} answerable questions: "
                  f"{sum(x['d_rr'] for x in rows) / len(rows):+.3f}", "",
                  "C3 (ceiling) is a confounder: questions the search already had at #1–2 can only get worse. "
                  "So each hypothesis is also tested **only inside that group** (last two columns).", "",
                  "| id | side | hypothesis | groups (n, mean dRR) | p | verdict | p inside 'base #1–2' | verdict inside |",
                  "|---|---|---|---|---|---|---|---|"]
        for hid, side, claim, feat in HYPOTHESES:
            groups, p = test(rows, feat)
            v = verdict(p)
            results[hid] = (groups, p, v)
            g = "<br>".join(f"{k}: n={n}, {m:+.3f}" for k, (n, m) in sorted(groups.items()))
            top_rows = [x for x in rows if x["base_top"] == "base had it at #1-2"]
            _, p_in = test(top_rows, feat) if feat != "base_top" else ({}, None)
            v_in = verdict(p_in) if feat != "base_top" else "-"
            lines.append(f"| {hid} | {side} | {claim} | {g} | {'' if p is None else f'{p:.3f}'} | **{v}** | "
                         f"{'' if p_in is None else f'{p_in:.3f}'} | {v_in} |")
        lines += ["", f"### Failed questions ({comp_v} worse than {base_v}) and the hypotheses that fit them", "",
                  "| q | type | base pos → comp pos | comp top-1 page kind | fitting hypotheses |", "|---|---|---|---|---|"]
        for x in sorted(rows, key=lambda x: x["d_rr"]):
            if x["d_rr"] >= 0:
                continue
            rs = failure_reasons(x, results)
            fmt = lambda p: "-" if p is None else str(p)  # noqa: E731
            lines.append(f"| q{x['id']} | {x['type']} | {fmt(x['base_pos'])} → {fmt(x['comp_pos'])} | {x['comp_top1_kind']} | "
                         f"{', '.join(rs) if rs else '(none supported yet — add a hypothesis)'} |")
        lines.append("")
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    out = Path("eval/results/question_features.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    print("wrote", REPORT, "and", out)


if __name__ == "__main__":
    main()
