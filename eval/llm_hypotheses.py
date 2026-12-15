"""Ask an LLM (Gemini by default) to read the failed questions and propose NEW hypotheses + how to test them.

Written by Claude (2026-12-16). Runs after eval/hypotheses.py (needs eval/results/question_features.csv).
The LLM only proposes; a hypothesis counts only after it is added to HYPOTHESES in hypotheses.py and tested.
Usage:  PYTHONPATH=src .venv/bin/python eval/llm_hypotheses.py [llm]     e.g. groq:openai/gpt-oss-20b
Output: docs/llm_hypotheses.md (append, dated)
"""

import csv
import sys
from datetime import date
from pathlib import Path

from docassist.generate.answer import call_llm

FEATURES = Path("eval/results/question_features.csv")
REPORT = Path("docs/hypotheses_report.md")
OUT = Path("docs/llm_hypotheses.md")

PROMPT = """You are helping analyse a retrieval system for AWS documentation.
A cross-encoder reranker (BAAI/bge-reranker-base) was applied on top of search results; for many questions the
correct page moved DOWN. Below: the hypotheses already tested (with results) and the questions that got worse.

Propose 5 NEW hypotheses that could explain the failures. Use two lenses:
- linguistic (question form, wh-words, negation, specificity, register, lexical overlap, etc.)
- computer science (model training data, input length, page types, candidate set, score calibration, etc.)
For each give: id, lens, claim (1 sentence), the feature to compute per question (precise), expected direction,
and the questions above it would explain. Output Markdown, a numbered list. Do not repeat tested hypotheses.

# Tested hypotheses (report)
{report}

# Questions that got worse (compared, base_pos -> comp_pos, top-1 page kind)
{rows}
"""


def main():
    llm = sys.argv[1] if len(sys.argv) > 1 else None
    rows = []
    with FEATURES.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if float(r["d_rr"]) < 0:
                rows.append(f"- [{r['compared']}] q{r['id']} ({r['type']}): {r['question']} | "
                            f"{r['base_pos'] or '-'} -> {r['comp_pos'] or '-'} | top1: {r['comp_top1_kind']}")
    report = REPORT.read_text(encoding="utf-8")[:12000]
    text = call_llm(PROMPT.format(report=report, rows="\n".join(rows)), model=llm)
    with OUT.open("a", encoding="utf-8") as f:
        f.write(f"\n\n## {date.today()} ({llm or 'default LLM'})\n\n{text}\n")
    print(text)


if __name__ == "__main__":
    main()
