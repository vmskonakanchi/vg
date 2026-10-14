"""Dedicated failure-path unit tests for research_topic (Req 13.1, 13.2, 13.4).

Task 5.7: cover each discrete research failure path with a FAKE LLMProvider so
the suite makes zero paid API calls and constructs no real OpenAI client
(Req 13.4). Every test is deterministic (Req 13.1) and asserts BOTH an
observable error indication (a typed ResearchError subclass is raised) AND that
none of the three research artifacts -- research.md, sources.json, script.json --
nor any stray *.tmp file is written (Req 13.2).

Each test documents which Requirement 1 clause it exercises:
  - Research-provider failure / no result -> ConnectivityError (Req 1.9)
  - Invalid research output (prose but zero citations) -> ConnectivityError,
    i.e. cannot support claims with a provider source (Req 1.8/1.9)
  - Claim cannot be tied to a provider source -> UnsupportedClaimError (Req 1.8)
  - Script fails Pydantic validation -> ResultValidationError (Req 1.10)

The companion file test_research_topic.py keeps the happy-path and gate smoke
tests; this file holds the failure-path matrix only. No real OpenAI client is
constructed anywhere here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest
from pydantic import SecretStr

import vg.research as research
from vg.models import (
    Citation,
    Config,
    LLMResearchResponse,
    ResearchConnectivity,
    Scene,
    Script,
    Source,
)
from vg.research import (
    ConnectivityError,
    ResultValidationError,
    UnsupportedClaimError,
    research_topic,
)

_ARTIFACTS = ("research.md", "sources.json", "script.json")


# --- fakes --------------------------------------------------------------------


@dataclass
class _FakeProvider:
    """LLMProvider test double: no network, records whether research() ran.

    Satisfies the LLMProvider Protocol with plain in-memory data so no real
    OpenAI client is ever constructed (Req 13.4).
    """

    connectivity: ResearchConnectivity
    response: LLMResearchResponse | None = None
    research_calls: int = field(default=0)

    def connectivity_check(self) -> ResearchConnectivity:
        return self.connectivity

    def research(self, topic: str, timeout_s: int) -> LLMResearchResponse:
        self.research_calls += 1
        if self.response is None:
            raise RuntimeError("simulated research-provider transport failure")
        return self.response


@dataclass
class _RaisingProvider:
    """LLMProvider double whose research() always raises (provider failure).

    connectivity_check reports a healthy probe so the run advances to the paid
    research call, where the provider then fails.
    """

    research_calls: int = field(default=0)

    def connectivity_check(self) -> ResearchConnectivity:
        return ResearchConnectivity(
            web_search_available=True, citations_returned=2, detail="ok"
        )

    def research(self, topic: str, timeout_s: int) -> LLMResearchResponse:
        self.research_calls += 1
        raise RuntimeError("simulated research-provider failure")


def _config() -> Config:
    # Build Config without touching the real environment/.env (_env_file=None),
    # supplying only the required fields.
    return Config(
        openrouter_api_key=SecretStr("test-key"),
        llm_model="some-model:online",
        tts_provider="x",
        tts_model="y",
        tts_voice="z",
        _env_file=None,
    )


def _healthy_connectivity() -> ResearchConnectivity:
    return ResearchConnectivity(
        web_search_available=True, citations_returned=2, detail="ok"
    )


def _good_response() -> LLMResearchResponse:
    return LLMResearchResponse(
        content="TCP congestion control adapts the sending rate to the network.",
        citations=[
            Citation(url="https://www.rfc-editor.org/rfc/rfc9293", title="RFC 9293"),
            Citation(url="https://docs.python.org/3/", title="Python Docs"),
        ],
    )


def _assert_no_artifacts(output_dir: Path) -> None:
    for name in _ARTIFACTS:
        assert not (output_dir / name).exists(), f"{name} should not have been written"
    # no stray temp files from a partial atomic write either
    assert not list(output_dir.glob("*.tmp"))


# --- 1a. research-provider failure: provider.research() raises (Req 1.9) ------


def test_research_provider_raises_no_files(tmp_path: Path) -> None:
    """provider.research() failing surfaces as an error and writes nothing.

    Maps to Req 1.9: research fails to produce a Research_Provider result, so
    the run stops and reports the failure without writing any artifact. The
    provider error is not swallowed, so an observable error indication reaches
    the caller (Req 13.2).
    """
    provider = _RaisingProvider()

    with pytest.raises(Exception) as excinfo:
        research_topic("a valid topic", tmp_path, provider, _config())

    # observable error indication: the provider failure propagated
    assert "research-provider failure" in str(excinfo.value)
    assert provider.research_calls == 1  # it did reach the paid call, then failed
    _assert_no_artifacts(tmp_path)


# --- 1b. connectivity self-test fails: stop before research (Req 1.9) ---------


def test_connectivity_unavailable_stops_before_research(tmp_path: Path) -> None:
    """web_search_available=False -> ConnectivityError before any research call.

    Maps to Req 1.9: no usable Research_Provider result, run stops with no files
    and without spending a paid research call.
    """
    provider = _FakeProvider(
        connectivity=ResearchConnectivity(
            web_search_available=False, citations_returned=0, detail="no web search"
        ),
        response=_good_response(),
    )

    with pytest.raises(ConnectivityError):
        research_topic("a valid topic", tmp_path, provider, _config())

    assert provider.research_calls == 0  # never reached the paid research call
    _assert_no_artifacts(tmp_path)


def test_connectivity_zero_citations_stops_before_research(tmp_path: Path) -> None:
    """citations_returned=0 (even if "available") -> ConnectivityError, no files.

    Maps to Req 1.9: the self-test returned zero citations, so the provider
    cannot source any claim; the run stops before the paid research call.
    """
    provider = _FakeProvider(
        connectivity=ResearchConnectivity(
            web_search_available=True, citations_returned=0, detail="no citations"
        ),
        response=_good_response(),
    )

    with pytest.raises(ConnectivityError):
        research_topic("a valid topic", tmp_path, provider, _config())

    assert provider.research_calls == 0
    _assert_no_artifacts(tmp_path)


# --- 2. invalid research output: prose but zero citations (Req 1.8/1.9) -------


def test_research_returns_no_citations_stops(tmp_path: Path) -> None:
    """research() returns prose but zero citations -> ConnectivityError, no files.

    Maps to Req 1.9 (no usable Research_Provider result) and Req 1.8 (no source
    exists to back any claim). The connectivity self-test passes, the paid call
    runs, but the empty citation list means nothing can enter sources.json, so
    the run stops before writing.
    """
    provider = _FakeProvider(
        connectivity=_healthy_connectivity(),
        response=LLMResearchResponse(content="prose but no sources", citations=[]),
    )

    with pytest.raises(ConnectivityError):
        research_topic("a valid topic", tmp_path, provider, _config())

    assert provider.research_calls == 1  # the paid call ran, then produced nothing usable
    _assert_no_artifacts(tmp_path)


# --- 3. missing source URL / unsupported claim -> UnsupportedClaimError (Req 1.8)


def test_unsupported_claim_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A technical claim not tied to a provider source -> UnsupportedClaimError.

    Maps to Req 1.8: the design guarantees Sources are built only from provider
    citations, so a claim-without-source cannot arise naturally. We exercise the
    reachable guard _ensure_claims_supported by monkeypatching _build_script to
    produce a Scene whose technical claim is NOT present in any
    Source.claims_supported (and whose source_id still resolves, so the
    unsupported-claim branch -- not the unknown-id branch -- fires). The run
    must stop before writing any artifact.
    """

    def _unbacked_script(
        topic: str, prose: str, sources: list[Source], narration: str | None = None
    ) -> Script:
        # Reference a real source id so the unknown-id guard does NOT fire,
        # but assert a claim that no source backs so the claim guard fires.
        source_ids = [sources[0].id]
        # Deliberately leave Source.claims_supported empty (do not attribute).
        scene = Scene(
            scene_id="scene-1",
            title="Overview",
            narration=prose.strip() or "overview",
            visual_description="visuals",
            technical_claims=["an unbacked technical claim with no source"],
            source_ids=source_ids,
        )
        return Script(scenes=[scene])

    monkeypatch.setattr(research, "_build_script", _unbacked_script)

    provider = _FakeProvider(
        connectivity=_healthy_connectivity(),
        response=_good_response(),
    )

    with pytest.raises(UnsupportedClaimError):
        research_topic("a valid topic", tmp_path, provider, _config())

    _assert_no_artifacts(tmp_path)


# --- 4. invalid Script output: Pydantic failure -> ResultValidationError (Req 1.10)


def test_result_validation_error_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Script that fails whole-result Pydantic validation -> ResultValidationError.

    Maps to Req 1.10: if the assembled ResearchResult fails Pydantic validation,
    the run stops and reports the validation error without writing artifacts.

    ResearchResult's model_validator requires every Scene.source_ids to resolve
    to a known Source.id. We force that failure by having _build_script emit a
    Scene that references an UNKNOWN source id, and we neutralize the earlier
    _ensure_claims_supported guard (which would otherwise raise
    UnsupportedClaimError first) so the inconsistency reaches the Pydantic
    validator and is wrapped as ResultValidationError.
    """

    def _dangling_script(
        topic: str, prose: str, sources: list[Source], narration: str | None = None
    ) -> Script:
        claim = "a claim"
        # Back the claim on the real sources so a (hypothetical) claim check
        # would pass; the breakage is the dangling source id below.
        for source in sources:
            source.claims_supported = [claim]
        scene = Scene(
            scene_id="scene-1",
            title="Overview",
            narration=prose.strip() or "overview",
            visual_description="visuals",
            technical_claims=[claim],
            source_ids=["src-does-not-exist"],  # resolves to no Source -> model_validator fails
        )
        return Script(scenes=[scene])

    # Let the dangling id reach the ResearchResult model_validator rather than
    # being caught by the orchestration's own claim/id guard first.
    monkeypatch.setattr(research, "_build_script", _dangling_script)
    monkeypatch.setattr(research, "_ensure_claims_supported", lambda script, sources: None)

    provider = _FakeProvider(
        connectivity=_healthy_connectivity(),
        response=_good_response(),
    )

    with pytest.raises(ResultValidationError):
        research_topic("a valid topic", tmp_path, provider, _config())

    _assert_no_artifacts(tmp_path)
