"""Offline tests for llm_client.py using a fake Hugging Face client (no network)."""
from types import SimpleNamespace

import pytest

import config
from modules import llm_client

REAL_COMPLETE = llm_client.complete  # conftest replaces the module attribute; keep the original


class FakeClient:
    def __init__(self, behaviours):
        self.behaviours = list(behaviours)
        self.calls = []

    def chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        b = self.behaviours.pop(0)
        if isinstance(b, Exception):
            raise b
        return b


def reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setattr(config, "HF_TOKEN", "t")
    monkeypatch.setattr(config, "LLM_MODEL", "some/model")
    monkeypatch.setattr(config, "LLM_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(llm_client, "_client", None)


def install(monkeypatch, fake):
    monkeypatch.setattr(llm_client, "_get_client", lambda: fake)


def test_success_and_request_shape(configured, monkeypatch):
    fake = FakeClient([reply("  hello  ")])
    install(monkeypatch, fake)
    assert REAL_COMPLETE("hi", system="be brief", max_tokens=5) == "hello"
    call = fake.calls[0]
    assert call["model"] == "some/model" and call["max_tokens"] == 5
    assert call["temperature"] == config.LLM_TEMPERATURE and call["seed"] == config.RANDOM_SEED
    assert [m["role"] for m in call["messages"]] == ["system", "user"]


def test_dict_style_response(configured, monkeypatch):
    install(monkeypatch, FakeClient([{"choices": [{"message": {"content": "ok"}}]}]))
    assert REAL_COMPLETE("hi") == "ok"


def test_retries_then_succeeds(configured, monkeypatch):
    fake = FakeClient([RuntimeError("429"), reply("fine")])
    install(monkeypatch, fake)
    assert REAL_COMPLETE("hi") == "fine" and len(fake.calls) == 2


def test_gives_up_returns_empty_never_raises(configured, monkeypatch):
    fake = FakeClient([RuntimeError("x")] * (config.LLM_MAX_RETRIES + 1))
    install(monkeypatch, fake)
    assert REAL_COMPLETE("hi") == "" and len(fake.calls) == config.LLM_MAX_RETRIES + 1


def test_malformed_response_is_a_failure_not_a_crash(configured, monkeypatch):
    install(monkeypatch, FakeClient([object()] * (config.LLM_MAX_RETRIES + 1)))
    assert REAL_COMPLETE("hi") == ""


def test_unconfigured_returns_empty_without_client(monkeypatch):
    monkeypatch.setattr(config, "HF_TOKEN", "")

    def must_not_be_called():
        raise AssertionError("client must not be created")

    monkeypatch.setattr(llm_client, "_get_client", must_not_be_called)
    assert REAL_COMPLETE("hi") == "" and not llm_client.is_configured()


def test_blank_prompt_returns_empty(configured):
    assert REAL_COMPLETE("   ") == ""
