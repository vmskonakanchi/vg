"""Guarantee that the unit suite makes zero paid external calls (Req 13.4, 13.5).

The session-scoped autouse guard in ``conftest.py`` patches the OpenAI client
constructor so any attempt to build a *real* client raises. These tests
document and verify that guarantee:

  - Constructing ``openai.OpenAI(...)`` directly raises the guard error.
  - Building a provider WITHOUT an injected fake client (so its ``__init__``
    reaches the real constructor) raises the guard error, proving that an
    unmocked external call fails the suite (Req 13.5).
  - Providers built with an injected fake client, or via ``__new__``, continue
    to work because they never hit the real constructor (Req 13.4).
"""
from __future__ import annotations

import openai
import pytest
from pydantic import SecretStr

from vg.generate_voice import OpenRouterTTSProvider
from vg.models import Config
from vg.research import OpenRouterLLMProvider


def _config() -> Config:
    """A Config that does not touch the real environment/.env."""
    return Config(
        openrouter_api_key=SecretStr("test-key"),
        llm_model="some-model:online",
        tts_provider="x",
        tts_model="y",
        tts_voice="z",
        _env_file=None,
    )


def test_direct_openai_construction_is_blocked() -> None:
    """A raw openai.OpenAI(...) construction raises the guard error (Req 13.5)."""
    with pytest.raises(RuntimeError, match="Unmocked OpenAI client construction"):
        openai.OpenAI(api_key="x")


def test_llm_provider_without_injected_client_is_blocked() -> None:
    """Building the LLM provider without a fake client hits the guard (Req 13.5).

    OpenRouterLLMProvider.__init__ constructs openai.OpenAI(...) when no client
    is injected, so an un-faked provider triggers the unmocked-call guard.
    """
    with pytest.raises(RuntimeError, match="Unmocked OpenAI client construction"):
        OpenRouterLLMProvider(_config())


def test_tts_provider_without_injected_client_is_blocked() -> None:
    """Building the TTS provider (no fake) hits the guard (Req 13.5).

    OpenRouterTTSProvider.__init__ always constructs openai.OpenAI(...), so it
    cannot be built in the unit suite without triggering the guard.
    """
    with pytest.raises(RuntimeError, match="Unmocked OpenAI client construction"):
        OpenRouterTTSProvider(_config())


def test_llm_provider_with_injected_client_bypasses_guard() -> None:
    """Injecting a fake client bypasses the real constructor (Req 13.4)."""

    class _FakeClient:
        pass

    fake = _FakeClient()
    provider = OpenRouterLLMProvider(_config(), client=fake)

    # The provider used the injected fake; no real client was constructed.
    assert provider._client is fake


def test_provider_via_new_bypasses_guard() -> None:
    """Building via __new__ skips __init__ entirely, so the guard never fires."""
    provider = OpenRouterTTSProvider.__new__(OpenRouterTTSProvider)
    sentinel = object()
    provider._client = sentinel

    assert provider._client is sentinel


@pytest.mark.allow_openai
def test_allow_openai_marker_restores_real_constructor() -> None:
    """The opt-out marker reinstates the genuine openai.OpenAI constructor.

    With the guard lifted, constructing a client no longer raises the guard
    RuntimeError. (We give an invalid base_url shape only to avoid any network;
    the point is simply that the guard RuntimeError is not raised.)
    """
    # Constructing a client here must NOT raise the guard RuntimeError.
    client = openai.OpenAI(api_key="x", base_url="https://example.invalid/v1")
    assert client is not None
