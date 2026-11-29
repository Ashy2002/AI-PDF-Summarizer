from types import SimpleNamespace

import pytest

from pdf_summarizer import cli
from pdf_summarizer.llm import ChatLLM, LLMConfig


def test_openai_requires_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        ChatLLM(LLMConfig(provider="openai"))


def test_ollama_needs_no_key_and_uses_local_url():
    llm = ChatLLM(LLMConfig(provider="ollama"))
    assert llm.model == "llama3.2"
    assert "localhost:11434" in str(llm.client.base_url)


def test_unknown_provider():
    with pytest.raises(ValueError):
        ChatLLM(LLMConfig(provider="nope"))


def test_complete_sends_expected_request(monkeypatch):
    llm = ChatLLM(LLMConfig(provider="openai", api_key="sk-test", model="my-model"))
    sent = {}

    def fake_create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="  hi  "))])

    monkeypatch.setattr(llm.client.chat.completions, "create", fake_create)
    assert llm.complete("sys", "usr", json_mode=True) == "hi"
    assert sent["model"] == "my-model"
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["messages"][0] == {"role": "system", "content": "sys"}


def test_cli_summarize_end_to_end(monkeypatch, sample_pdf, tmp_path, capsys):
    monkeypatch.setattr(cli.ChatLLM, "complete", lambda self, system, user, **kw: "A short summary.")
    out_file = tmp_path / "out.txt"
    code = cli.main(["--provider", "ollama", "-o", str(out_file), "summarize", str(sample_pdf)])
    assert code == 0
    assert "A short summary." in capsys.readouterr().out
    assert out_file.read_text() == "A short summary."


def test_cli_missing_file(capsys):
    assert cli.main(["--provider", "ollama", "summarize", "nope.pdf"]) == 1
    assert "not found" in capsys.readouterr().err


@pytest.mark.parametrize("provider,param", [("openai", "max_completion_tokens"), ("ollama", "max_tokens")])
def test_token_limit_parameter_per_provider(monkeypatch, provider, param):
    llm = ChatLLM(LLMConfig(provider=provider, api_key="sk-test"))
    sent = {}
    monkeypatch.setattr(
        llm.client.chat.completions,
        "create",
        lambda **kw: (
            sent.update(kw) or SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="x"))])
        ),
    )
    llm.complete("s", "u", max_tokens=123)
    assert sent[param] == 123
