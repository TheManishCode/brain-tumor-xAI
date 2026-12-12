"""Provider wiring: NVIDIA first, Gemini still available, nothing else changes."""

import json

import pytest

from server.chatbot import llm_client


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def read(self) -> bytes:
        return self._payload


def _completion(content):
    return json.dumps({"choices": [{"message": {"content": content}}]}).encode()


def test_call_nvidia_requires_a_key(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    with pytest.raises(ValueError, match="NVIDIA_API_KEY"):
        llm_client.call_nvidia("hello")


def test_call_nvidia_sends_the_key_and_returns_content(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    seen = {}

    def fake_urlopen(request, timeout=None, context=None):
        seen["url"] = request.full_url
        seen["auth"] = request.get_header("Authorization")
        seen["body"] = json.loads(request.data.decode())
        return _FakeResponse(_completion("  ready  "))

    monkeypatch.setattr(llm_client.urllib.request, "urlopen", fake_urlopen)

    answer = llm_client.call_nvidia("ping", temperature=0.1, max_tokens=16, system="be brief")

    assert answer == "ready"
    assert seen["url"] == llm_client.NVIDIA_URL
    assert seen["auth"] == "Bearer nvapi-test"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "be brief"}
    assert seen["body"]["messages"][1] == {"role": "user", "content": "ping"}
    assert seen["body"]["model"] == llm_client.get_nvidia_model()


def test_call_nvidia_refuses_a_reasoning_only_answer(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setattr(
        llm_client.urllib.request,
        "urlopen",
        lambda request, timeout=None, context=None: _FakeResponse(_completion(None)),
    )

    with pytest.raises(RuntimeError, match="no content"):
        llm_client.call_nvidia("hello")


def test_nvidia_is_tried_before_gemini(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test")
    calls = []

    def fake_nvidia(prompt, temperature=0.7, max_tokens=800, system=""):
        calls.append("nvidia")
        return "from nvidia"

    def fake_gemini(prompt, temperature=0.7, max_tokens=800):
        calls.append("gemini")
        return "from gemini"

    monkeypatch.setattr(llm_client, "call_nvidia", fake_nvidia)
    monkeypatch.setattr(llm_client, "call_gemini", fake_gemini)

    text, model = llm_client.call_llm("question")

    assert text == "from nvidia"
    assert calls == ["nvidia"]
    assert model == llm_client.get_nvidia_model()


def test_gemini_still_answers_when_nvidia_fails(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test")

    def failing_nvidia(*args, **kwargs):
        raise RuntimeError("NVIDIA rate limited")

    monkeypatch.setattr(llm_client, "call_nvidia", failing_nvidia)
    monkeypatch.setattr(llm_client, "call_gemini", lambda *a, **k: "from gemini")

    text, model = llm_client.call_llm("question")

    assert text == "from gemini"
    assert model == "gemini-2.0-flash"


def test_available_providers_lists_nvidia_first(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    assert llm_client.get_available_providers()[:2] == ["nvidia", "gemini"]
