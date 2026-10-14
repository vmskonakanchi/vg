"""Smoke tests for research_topic orchestration (validate-then-write).

These tests use a FAKE LLMProvider (no network, no real OpenAI client) to
exercise the orchestration happy path and the key stop-without-writing gates:
  - topic too short / too long / whitespace-only -> no files written (Req 1.2),
  - connectivity failure -> stops before research, no research call, no files
    (Req 1.9),
  - success -> research.md, sources.json, script.json all written and valid
    (Req 1.4, 1.5, 1.7),
  - non-writable output_dir -> no partial files (Req 1.11).

The exhaustive property coverage (topic-length bounds 5.5, citation-only 5.6)
and the full failure-path matrix (5.7) live in separate tasks; this file keeps
a couple of focused smoke tests only.

No real OpenAI client is constructed anywhere here.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from pydantic import SecretStr

from vg.models import Citation, Config, LLMResearchResponse, ResearchConnectivity
from vg.research import (
    ConnectivityError,
    InputValidationError,
    OutputDirectoryError,
    research_topic,
)

_ARTIFACTS = ("research.md", "sources.json", "script.json")


# --- fake provider ------------------------------------------------------------


@dataclass
class _FakeProvider:
    """LLMProvider test double: no network, records whether research() ran."""

    connectivity: ResearchConnectivity
    response: LLMResearchResponse
    research_calls: int = field(default=0)

    def connectivity_check(self) -> ResearchConnectivity:
        return self.connectivity

    def research(self, topic: str, timeout_s: int) -> LLMResearchResponse:
        self.research_calls += 1
        return self.response


def _config() -> Config:
    # Build Config without touching the real environment/.env.
    return Config(
        openrouter_api_key=SecretStr("test-key"),
        llm_model="some-model:online",
        tts_provider="x",
        tts_model="y",
        tts_voice="z",
        _env_file=None,
    )


def _good_provider() -> _FakeProvider:
    return _FakeProvider(
        connectivity=ResearchConnectivity(
            web_search_available=True, citations_returned=2, detail="ok"
        ),
        response=LLMResearchResponse(
            content="TCP congestion control adapts the sending rate to the network.",
            citations=[
                Citation(url="https://www.rfc-editor.org/rfc/rfc9293", title="RFC 9293"),
                Citation(url="https://docs.python.org/3/", title="Python Docs"),
            ],
        ),
    )


def _assert_no_artifacts(output_dir: Path) -> None:
    for name in _ARTIFACTS:
        assert not (output_dir / name).exists(), f"{name} should not have been written"
    # no stray temp files either
    assert not list(output_dir.glob("*.tmp"))


# --- success path -------------------------------------------------------------


def test_success_writes_all_three_valid_artifacts(tmp_path: Path) -> None:
    provider = _good_provider()

    result = research_topic("TCP congestion control", tmp_path, provider, _config())

    # all three artifacts exist and are non-empty
    for name in _ARTIFACTS:
        path = tmp_path / name
        assert path.exists() and path.stat().st_size > 0

    # sources.json parses and contains only cited URLs
    sources = json.loads((tmp_path / "sources.json").read_text())
    urls = {s["url"].rstrip("/") for s in sources}
    cited = {c.url.rstrip("/") for c in provider.response.citations}
    assert urls <= cited

    # script.json parses and every scene source id resolves to a source
    script = json.loads((tmp_path / "script.json").read_text())
    known_ids = {s["id"] for s in sources}
    assert len(script["scenes"]) >= 1
    for scene in script["scenes"]:
        assert scene["source_ids"]
        assert set(scene["source_ids"]) <= known_ids

    # returned result matches what we wrote
    assert result.sources
    assert result.script.scenes


# --- topic gate: write nothing on reject (Req 1.2) ----------------------------


@pytest.mark.parametrize(
    "topic",
    [
        "",                     # empty
        "   \n\t ",             # whitespace-only -> 0 non-whitespace chars
        "x" * 501,              # over the 500 non-whitespace limit
    ],
)
def test_invalid_topic_writes_nothing(topic: str, tmp_path: Path) -> None:
    provider = _good_provider()

    with pytest.raises(InputValidationError):
        research_topic(topic, tmp_path, provider, _config())

    assert provider.research_calls == 0  # never reached the research call
    _assert_no_artifacts(tmp_path)


# --- connectivity gate: stop before research, no files (Req 1.9) --------------


def test_connectivity_failure_stops_before_research(tmp_path: Path) -> None:
    provider = _FakeProvider(
        connectivity=ResearchConnectivity(
            web_search_available=False, citations_returned=0, detail="no web search"
        ),
        response=_good_provider().response,
    )

    with pytest.raises(ConnectivityError):
        research_topic("a valid topic", tmp_path, provider, _config())

    assert provider.research_calls == 0  # must not reach the paid research call
    _assert_no_artifacts(tmp_path)


def test_research_without_citations_stops(tmp_path: Path) -> None:
    provider = _FakeProvider(
        connectivity=ResearchConnectivity(
            web_search_available=True, citations_returned=1, detail="ok"
        ),
        response=LLMResearchResponse(content="prose but no sources", citations=[]),
    )

    with pytest.raises(ConnectivityError):
        research_topic("a valid topic", tmp_path, provider, _config())

    assert provider.research_calls == 1
    _assert_no_artifacts(tmp_path)


# --- non-writable directory: no partial files (Req 1.11) ----------------------


@pytest.mark.skipif(
    sys.platform.startswith("win"), reason="POSIX permission bits required"
)
@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses write permission bits")
def test_non_writable_dir_writes_no_partial_files(tmp_path: Path) -> None:
    ro_dir = tmp_path / "readonly"
    ro_dir.mkdir()
    os.chmod(ro_dir, 0o500)  # read + execute, no write
    try:
        provider = _good_provider()
        with pytest.raises(OutputDirectoryError):
            research_topic("a valid topic", ro_dir, provider, _config())
        _assert_no_artifacts(ro_dir)
    finally:
        os.chmod(ro_dir, 0o700)  # restore so tmp cleanup can remove it


# --- narration rewrite (natural, citation-free spoken script) ----------------


@dataclass
class _RewritingProvider(_FakeProvider):
    """A fake provider that ALSO exposes a `_create` chat seam.

    `research_topic` routes the narration rewrite through `provider._create`.
    This double records the rewrite prompt it received and returns a canned
    "rewritten" narration so tests can assert the scene narration comes from the
    rewrite, not the raw cited prose. No network, no real OpenAI client.
    """

    rewritten: str = "This is the natural spoken narration."
    create_calls: list[str] = field(default_factory=list)

    def _create(self, messages, timeout_s, *, model=None):  # noqa: ANN001
        # Record the prompt text so the test can assert the research prose was
        # handed to the rewrite call.
        self.create_calls.append(messages[0]["content"])

        class _Msg:
            content = self.rewritten

        class _Choice:
            message = _Msg()

        class _Completion:
            choices = [_Choice()]

        return _Completion()


def test_narration_rewrite_replaces_cited_prose(tmp_path: Path) -> None:
    """The scene narration is the rewritten spoken script, not the raw prose."""
    provider = _RewritingProvider(
        connectivity=ResearchConnectivity(
            web_search_available=True, citations_returned=2, detail="ok"
        ),
        response=LLMResearchResponse(
            content="TCP adapts the rate [1]. See https://example.com for details.",
            citations=[
                Citation(url="https://www.rfc-editor.org/rfc/rfc9293", title="RFC 9293"),
                Citation(url="https://docs.python.org/3/", title="Python Docs"),
            ],
        ),
    )

    result = research_topic("TCP congestion control", tmp_path, provider, _config())

    # The rewrite seam was invoked and received the raw research prose.
    assert len(provider.create_calls) == 1
    assert "TCP adapts the rate" in provider.create_calls[0]

    # The scene narration is the rewritten script (no citation markers / URLs).
    narration = result.script.scenes[0].narration
    assert narration == "This is the natural spoken narration."
    assert "[1]" not in narration
    assert "https://" not in narration

    # research.md still preserves the original cited prose for traceability.
    assert "https://example.com" in (tmp_path / "research.md").read_text()


def test_narration_rewrite_falls_back_to_prose_on_failure(tmp_path: Path) -> None:
    """If the rewrite call raises, research still completes using the prose."""
    from vg.models import Config as _Config
    from vg.research import rewrite_narration

    def _boom(messages, timeout_s, *, model=None):  # noqa: ANN001
        raise RuntimeError("rewrite model unavailable")

    cfg = _config()
    prose = "The original cited prose [1]."
    out = rewrite_narration(prose, "a topic", _boom, cfg)
    # Falls back to the stripped prose rather than raising.
    assert out == prose
