"""Generate the answer with sources from retrieved docs.

Flow:
    question + docs -> prompt -> LLM -> answer text + source urls

Output format (MVP):
    - Service(s) that fit
    - Why
    - First step
    - Sources: [1] url, [2] url ...

TODO (Yamato):
    - Choose LLM (Bedrock or another API), key in .env
    - Prompt rule: use ONLY the given docs; if not enough, say "not found"
"""

from dataclasses import dataclass

from docassist.retrieve.mcp import Doc


@dataclass
class Answer:
    text: str
    sources: list[str]  # urls actually used


def build_prompt(question: str, docs: list[Doc]) -> str:
    """Put numbered docs ([1] title / url / text) + the question + rules into one prompt."""
    raise NotImplementedError


def answer(question: str, docs: list[Doc]) -> Answer:
    """Call the LLM and return the answer with sources."""
    # pseudo:
    #   prompt = build_prompt(question, docs)
    #   text = call LLM(prompt)
    #   sources = urls of docs cited in text ([1], [2] ...)
    #   return Answer(text, sources)
    raise NotImplementedError


if __name__ == "__main__":
    # quick check (v0):
    # from docassist.retrieve import mcp
    # q = "How do I host a static website on AWS?"
    # print(answer(q, mcp.search(q)))
    pass
