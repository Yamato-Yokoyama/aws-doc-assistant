"""Generate the answer with sources from retrieved docs.

Flow:
    question + docs -> prompt -> LLM -> answer text + source urls

Output format (MVP):
    - Service(s) that fit
    - Why
    - First step
    - Sources: [1] url, [2] url ...

Written by Claude (2026-11-21) at Yamato's request (wiring part); Yamato reads and explains it.
LLM: Gemini first (GEMINI_API_KEY in .env). Bedrock later: only call_llm() changes.
"""

import os
import re
from dataclasses import dataclass

from dotenv import load_dotenv

from docassist.retrieve.mcp import Doc

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

RULES = """You answer questions about AWS using ONLY the numbered documents below.
- Answer in this format:
  Service: <which AWS service(s) fit>
  Why: <1-3 sentences>
  First step: <one concrete first action>
- Cite documents inline like [1], [2]. Only cite documents you actually used.
- If the documents are not enough to answer, reply exactly: NOT FOUND in the given documents.
- Do not use outside knowledge."""


@dataclass
class Answer:
    text: str
    sources: list[str]  # urls actually used


BEGINNER_RULE = """
- The reader is new to AWS. The first time you use an AWS or cloud term (e.g. "serverless", "bucket", "IAM role"),
  explain it in plain words in parentheses. Keep sentences short."""


def build_prompt(question: str, docs: list[Doc], beginner: bool = False) -> str:
    """Put numbered docs ([1] title / url / text) + the question + rules into one prompt.

    beginner (Claude 2026-12-16): add BEGINNER_RULE (plain-word explanations of terms)."""
    blocks = []
    for i, d in enumerate(docs, start=1):
        blocks.append(f"[{i}] {d.title}\nURL: {d.url}\n{d.text}")
    docs_part = "\n\n".join(blocks)
    rules = RULES + (BEGINNER_RULE if beginner else "")
    return f"{rules}\n\n# Documents\n{docs_part}\n\n# Question\n{question}"


def call_llm(prompt: str, model: str | None = None) -> str:
    """Send the prompt to the LLM and return its text. (Swap this for Bedrock later.)

    model (Claude 2026-11-24, multi-model): None -> MODEL (Gemini, .env GEMINI_MODEL).
        "gemini-..."      -> Gemini API
        "hf:<repo id>"    -> Hugging Face Inference API (needs HF_TOKEN in .env; 11-24: needs paid credits)
        "groq:<model>"    -> Groq API, free tier (needs GROQ_API_KEY in .env), e.g. "groq:openai/gpt-oss-20b"
    """
    if model is None:
        return _call_free_with_fallback(prompt)
    if model.startswith("hf:"):
        return _call_hf(prompt, model[3:])
    if model.startswith("groq:"):
        return _call_groq(prompt, model[5:])

    from google import genai  # pip install google-genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    from google.genai import types

    # temperature=0 + fixed seed: make rewrites as repeatable as possible (11-22: 0.35 / 0.45 between runs)
    config = types.GenerateContentConfig(temperature=0, seed=0)
    response = client.models.generate_content(model=model, contents=prompt, config=config)
    return response.text or ""


# Fallback (Claude 2026-12-18, Yamato: "never become paid"): only free-tier APIs are in this chain.
# Gemini -> Groq. Hugging Face is NOT here (needs paid credits). When both are out of free quota,
# raise LLMLimitError so the app says "try again later" instead of calling anything paid.
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "groq:openai/gpt-oss-20b")


class LLMLimitError(RuntimeError):
    """All free LLMs failed (usually free-tier limit reached)."""


def _call_free_with_fallback(prompt: str) -> str:
    errors = []
    chain = [MODEL]
    if os.getenv("GROQ_API_KEY") and FALLBACK_MODEL.startswith("groq:"):
        chain.append(FALLBACK_MODEL)
    for m in chain:
        try:
            return call_llm(prompt, model=m)
        except Exception as e:  # rate limit / quota / network: try the next free model
            errors.append(f"{m}: {type(e).__name__}")
    raise LLMLimitError("; ".join(errors))


def _call_groq(prompt: str, model: str) -> str:
    """Groq (OpenAI-compatible chat API). temperature 0 / seed 0 like Gemini."""
    import httpx

    r = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "seed": 0,
        },
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


def _call_hf(prompt: str, repo_id: str) -> str:
    """Hugging Face Inference API (chat). temperature 0 / seed 0 like Gemini."""
    from huggingface_hub import InferenceClient  # pip install huggingface_hub

    client = InferenceClient(model=repo_id, token=os.environ["HF_TOKEN"])
    out = client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        seed=0,
        max_tokens=200,
    )
    return out.choices[0].message.content or ""


def cited_urls(text: str, docs: list[Doc]) -> list[str]:
    """Find [n] in the answer and turn them into urls (in order, no duplicates)."""
    urls = []
    for n in re.findall(r"\d+", " ".join(re.findall(r"\[([\d,\s]+)\]", text))):
        i = int(n) - 1
        if 0 <= i < len(docs) and docs[i].url not in urls:
            urls.append(docs[i].url)
    return urls


def answer(question: str, docs: list[Doc], beginner: bool = False) -> Answer:
    """Call the LLM and return the answer with sources."""
    text = call_llm(build_prompt(question, docs, beginner=beginner))
    return Answer(text=text, sources=cited_urls(text, docs))


if __name__ == "__main__":
    # quick check: python -m docassist.generate.answer
    from docassist.retrieve import mcp

    q = "How do I host a static website on AWS?"
    a = answer(q, mcp.search(q))
    print(a.text)
    print("\nSources:")
    for i, u in enumerate(a.sources, start=1):
        print(f"[{i}] {u}")
