"""Build a local corpus of AWS doc pages: every URL that appears in any eval run (candidates + relevant pages).

Written by Claude (2026-12-16). Used by:
  - eval/hypotheses.py (word overlap between question and the correct page)
  - retrieve/backends.py BM25 / TF-IDF / Elasticsearch / OpenSearch (search over the same pages)
Output: eval/cache/pages.jsonl  {"url", "title", "text"}  (git-ignored; re-run to rebuild; resumes)
Usage:  PYTHONPATH=src .venv/bin/python eval/build_corpus.py [max_length]
"""

import asyncio
import glob
import json
import os
import re
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from docassist.retrieve.mcp import SERVER_PATH

OUT = Path("eval/cache/pages.jsonl")


def all_urls() -> list[str]:
    urls = set()
    for f in glob.glob("eval/results/v1set_*.json"):
        for r in json.load(open(f))["result"]:
            urls.update(r["retrieved_urls"])
            urls.update(r.get("relevant_urls") or [])
    return sorted(urls)


def title_of(text: str, url: str) -> str:
    m = re.search(r"^#\s+(.+)$", text, re.M)
    return m.group(1).strip() if m else url.rsplit("/", 1)[-1]


async def main(max_length: int):
    done = set()
    if OUT.exists():
        done = {json.loads(l)["url"] for l in OUT.read_text().splitlines() if l.strip()}
    todo = [u for u in all_urls() if u not in done]
    print(f"{len(done)} cached, {len(todo)} to fetch")
    params = StdioServerParameters(command=str(SERVER_PATH), args=[], env=os.environ.copy())
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            with OUT.open("a", encoding="utf-8") as f:
                for i, url in enumerate(todo, 1):
                    try:
                        res = await s.call_tool("read_documentation", arguments={"url": url, "max_length": max_length})
                        text = res.content[0].text if res.content else ""
                    except Exception as e:  # keep going; failed pages are retried next run
                        print("fail", url, type(e).__name__)
                        continue
                    f.write(json.dumps({"url": url, "title": title_of(text, url), "text": text}, ensure_ascii=False) + "\n")
                    if i % 50 == 0:
                        f.flush(); print(i, "/", len(todo))


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 8000))
