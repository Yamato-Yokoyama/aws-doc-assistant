from docassist.generate import answer


def test_gemini_fails_then_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    def fake(prompt, model=None):
        if model is None:
            return answer._call_free_with_fallback(prompt)
        if model.startswith("groq:"):
            return "from groq"
        raise RuntimeError("429")
    monkeypatch.setattr(answer, "call_llm", fake)
    assert answer._call_free_with_fallback("q") == "from groq"


def test_all_fail_raises_and_never_calls_hf(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    called = []
    def fake(prompt, model=None):
        called.append(model)
        raise RuntimeError("429")
    monkeypatch.setattr(answer, "call_llm", fake)
    try:
        answer._call_free_with_fallback("q")
        assert False
    except answer.LLMLimitError:
        pass
    assert not any(m.startswith("hf:") for m in called)
