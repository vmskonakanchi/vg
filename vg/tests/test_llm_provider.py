"""Unit tests for the OpenRouter LLM provider mapping.

These tests use a FAKE OpenAI-style client (no network, no real client
construction) injected into OpenRouterLLMProvider. They verify that:
  - citation annotations on the assistant message map to Citation objects and
    into LLMResearchResponse (Req 1.7),
  - connectivity_check passes only when >= 1 citation comes back (Req 1.9),
  - provider/transport failures during the probe report unavailable rather
    than raising.

No real OpenAI client is constructed anywhere here: the provider is always
given an injected fake client.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import SecretStr

from vg.models import Config
from vg.research import OpenRouterLLMProvider


# --- fake OpenAI-style client -------------------------------------------------


@dataclass
class _FakeURLCitation:
    url: str
    title: str


@dataclass
class _FakeAnnotation:
    url_citation: _FakeURLCitation
    type: str = "url_citation"


@dataclass
class _FakeMessage:
    content: str = ""
    annotations: list[_FakeAnnotation] = field(default_factory=list)


@dataclass
class _FakeChoice:
    message: _FakeMessage


@dataclass
class _FakeCompletion:
    choices: list[_FakeChoice]


class _FakeCompletions:
    def __init__(self, result: Any) -> None:
        self._result = result
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


class _FakeChat:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.completions = completions


class _FakeClient:
    """Mimics the slice of the OpenAI client the provider uses."""

    def __init__(self, result: Any) -> None:
        self.chat = _FakeChat(_FakeCompletions(result))


def _config() -> Config:
    # Build a Config without touching the real environment/.env.
    return Config(
        openrouter_api_key=SecretStr("test-key"),
        llm_model="some-model:online",
        tts_provider="x",
        tts_model="y",
        tts_voice="z",
        _env_file=None,
    )


def _completion_with(citations: list[tuple[str, str]], content: str = "prose") -> _FakeCompletion:
    annotations = [
        _FakeAnnotation(url_citation=_FakeURLCitation(url=url, title=title))
        for url, title in citations
    ]
    return _FakeCompletion(
        choices=[_FakeChoice(message=_FakeMessage(content=content, annotations=annotations))]
    )


# --- research() mapping -------------------------------------------------------


def test_research_maps_annotations_to_citations() -> None:
    completion = _completion_with(
        [
            ("https://docs.python.org/3/", "Python Docs"),
            ("https://www.rfc-editor.org/rfc/rfc9293", "RFC 9293"),
        ],
        content="generated research prose",
    )
    provider = OpenRouterLLMProvider(_config(), client=_FakeClient(completion))

    response = provider.research("TCP congestion control", timeout_s=30)

    assert response.content == "generated research prose"
    assert [(c.url, c.title) for c in response.citations] == [
        ("https://docs.python.org/3/", "Python Docs"),
        ("https://www.rfc-editor.org/rfc/rfc9293", "RFC 9293"),
    ]


def test_research_without_citations_returns_empty_list() -> None:
    completion = _completion_with([], content="no sources here")
    provider = OpenRouterLLMProvider(_config(), client=_FakeClient(completion))

    response = provider.research("anything", timeout_s=30)

    assert response.content == "no sources here"
    assert response.citations == []


def test_research_tolerates_dict_shaped_annotations() -> None:
    # Some providers serialize annotations as plain dicts; extraction must cope.
    dict_completion = {
        "choices": [
            {
                "message": {
                    "content": "dict prose",
                    "annotations": [
                        {
                            "type": "url_citation",
                            "url_citation": {"url": "https://example.org/a", "title": "A"},
                        },
                        # malformed entry (no url) is skipped
                        {"type": "url_citation", "url_citation": {"title": "no url"}},
                    ],
                }
            }
        ]
    }
    provider = OpenRouterLLMProvider(_config(), client=_FakeClient(dict_completion))

    response = provider.research("topic", timeout_s=10)

    assert response.content == "dict prose"
    assert [(c.url, c.title) for c in response.citations] == [
        ("https://example.org/a", "A"),
    ]


def test_research_missing_title_falls_back_to_url() -> None:
    completion = _completion_with([("https://example.com/x", "")])
    provider = OpenRouterLLMProvider(_config(), client=_FakeClient(completion))

    response = provider.research("topic", timeout_s=10)

    assert len(response.citations) == 1
    assert response.citations[0].url == "https://example.com/x"
    assert response.citations[0].title == "https://example.com/x"


# --- connectivity_check() -----------------------------------------------------


def test_connectivity_check_passes_with_citations() -> None:
    completion = _completion_with([("https://standards.ieee.org/", "IEEE")])
    provider = OpenRouterLLMProvider(_config(), client=_FakeClient(completion))

    result = provider.connectivity_check()

    assert result.web_search_available is True
    assert result.citations_returned == 1


def test_connectivity_check_fails_without_citations() -> None:
    completion = _completion_with([])
    provider = OpenRouterLLMProvider(_config(), client=_FakeClient(completion))

    result = provider.connectivity_check()

    assert result.web_search_available is False
    assert result.citations_returned == 0


def test_connectivity_check_handles_provider_failure() -> None:
    provider = OpenRouterLLMProvider(
        _config(), client=_FakeClient(RuntimeError("boom"))
    )

    result = provider.connectivity_check()

    assert result.web_search_available is False
    assert result.citations_returned == 0
    assert "boom" in result.detail


def test_provider_passes_timeout_through_to_client() -> None:
    completion = _completion_with([("https://example.com", "e")])
    fake = _FakeClient(completion)
    provider = OpenRouterLLMProvider(_config(), client=fake)

    provider.research("topic", timeout_s=42)

    assert fake.chat.completions.calls[-1]["timeout"] == 42
    assert fake.chat.completions.calls[-1]["model"] == "some-model:online"
