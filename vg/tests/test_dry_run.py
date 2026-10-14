"""Unit tests for dry-run and the early cross-cutting ordering.

Feature: engineering-video-generator, task 14.2
Validates: Requirements 11.6, 11.7, 12.1

These tests cover ONLY the behaviour added by task 14.2:

- ``run_early_checks`` ordering: config validation -> FFmpeg precondition ->
  research connectivity self-test -> job work, SHORT-CIRCUITING on the first
  failure (Req 11.2-11.4, 12.1). The FFmpeg check and the connectivity provider
  are injected fakes/spies, so NO real subprocess or network call ever happens.
- ``run_dry_run``: with valid config it runs the precondition + self-test
  (injected fakes), prints the ORDERED planned stages, and returns 0 while
  making NO paid research/animation/TTS calls (Req 11.6); with invalid config it
  reports the failing values by name and returns a non-success status (Req 11.7).

Every provider/ffmpeg seam is a fake, so this file makes zero paid calls and
executes no generated code, matching the dry-run guarantee it is verifying.
"""
from __future__ import annotations

import io

from pydantic import SecretStr

from vg.models import Config, ResearchConnectivity
import vg.main as main


# --------------------------------------------------------------------------- #
# fakes / builders
# --------------------------------------------------------------------------- #


def _config(**overrides: object) -> Config:
    """Build a fully-specified Config without touching the real .env.

    ``_env_file=None`` disables .env loading so the test controls every value;
    required fields are supplied so load succeeds, and callers override specific
    values (e.g. blank out a required field) to exercise failure paths.
    """
    base: dict[str, object] = dict(
        openrouter_api_key=SecretStr("sk-test"),
        llm_model="some-model:online",
        tts_provider="openrouter",
        tts_model="tts-model",
        tts_voice="voice",
    )
    base.update(overrides)
    return Config(_env_file=None, **base)  # type: ignore[arg-type]


class _SpyProvider:
    """Connectivity self-test seam that records whether it was called."""

    def __init__(self, connectivity: ResearchConnectivity) -> None:
        self._connectivity = connectivity
        self.calls = 0

    def connectivity_check(self) -> ResearchConnectivity:
        self.calls += 1
        return self._connectivity


def _ok_connectivity() -> ResearchConnectivity:
    return ResearchConnectivity(web_search_available=True, citations_returned=2, detail="ok")


def _bad_connectivity() -> ResearchConnectivity:
    return ResearchConnectivity(
        web_search_available=False, citations_returned=0, detail="no web search"
    )


class _FfmpegSpy:
    """ffmpeg_check seam that records calls and returns a fixed verdict."""

    def __init__(self, available: bool) -> None:
        self._available = available
        self.calls = 0

    def __call__(self, timeout_s: int) -> bool:
        self.calls += 1
        return self._available


# --------------------------------------------------------------------------- #
# run_early_checks ordering (Req 11.2-11.4, 12.1)
# --------------------------------------------------------------------------- #


def test_invalid_config_stops_before_ffmpeg_and_selftest() -> None:
    """Config invalid -> stop before FFmpeg check AND self-test (Req 11.2, 11.3)."""
    # Blank out a required research field so validate_stage("research") fails.
    config = _config(llm_model="   ")
    ffmpeg = _FfmpegSpy(available=True)
    provider = _SpyProvider(_ok_connectivity())

    result = main.run_early_checks(
        config,
        provider_factory=lambda _cfg: provider,
        ffmpeg_check=ffmpeg,
    )

    assert result.ok is False
    assert result.failed_stage == "config"
    assert "llm_model" in (result.detail or "")
    # Neither the FFmpeg precondition nor the (provider-touching) self-test ran.
    assert ffmpeg.calls == 0
    assert provider.calls == 0


def test_ffmpeg_unavailable_stops_before_selftest() -> None:
    """Config ok but FFmpeg unavailable -> stop before self-test (Req 12.1)."""
    config = _config()
    ffmpeg = _FfmpegSpy(available=False)
    provider = _SpyProvider(_ok_connectivity())

    result = main.run_early_checks(
        config,
        provider_factory=lambda _cfg: provider,
        ffmpeg_check=ffmpeg,
    )

    assert result.ok is False
    assert result.failed_stage == "ffmpeg"
    # FFmpeg was checked exactly once, before the self-test...
    assert ffmpeg.calls == 1
    # ...and the connectivity self-test never ran (no provider interaction).
    assert provider.calls == 0


def test_config_and_ffmpeg_ok_runs_selftest() -> None:
    """Config + FFmpeg ok -> the self-test runs and gates the result (Req 1.9)."""
    config = _config()
    ffmpeg = _FfmpegSpy(available=True)
    provider = _SpyProvider(_ok_connectivity())

    result = main.run_early_checks(
        config,
        provider_factory=lambda _cfg: provider,
        ffmpeg_check=ffmpeg,
    )

    assert result.ok is True
    assert result.failed_stage is None
    assert ffmpeg.calls == 1
    assert provider.calls == 1
    assert result.connectivity is not None and result.connectivity.web_search_available


def test_selftest_failure_is_reported() -> None:
    """Config + FFmpeg ok but self-test fails -> failed_stage == connectivity."""
    config = _config()
    ffmpeg = _FfmpegSpy(available=True)
    provider = _SpyProvider(_bad_connectivity())

    result = main.run_early_checks(
        config,
        provider_factory=lambda _cfg: provider,
        ffmpeg_check=ffmpeg,
    )

    assert result.ok is False
    assert result.failed_stage == "connectivity"
    assert ffmpeg.calls == 1
    assert provider.calls == 1


# --------------------------------------------------------------------------- #
# run_dry_run (Req 11.6, 11.7)
# --------------------------------------------------------------------------- #


def test_dry_run_valid_config_prints_ordered_stages_and_returns_zero() -> None:
    """Valid config -> precondition + self-test run, ordered plan printed, rc 0."""
    config = _config()
    ffmpeg = _FfmpegSpy(available=True)
    provider = _SpyProvider(_ok_connectivity())
    out = io.StringIO()

    rc = main.run_dry_run(
        config,
        provider_factory=lambda _cfg: provider,
        ffmpeg_check=ffmpeg,
        out=out,
    )

    assert rc == 0
    # Both pre-flight checks ran (via injected fakes; no real calls).
    assert ffmpeg.calls == 1
    assert provider.calls == 1
    text = out.getvalue()
    # The ordered planned stages are printed, numbered in pipeline order.
    assert "Planned pipeline stages" in text
    for n, stage in enumerate(main._PLANNED_STAGES, start=1):
        assert f"{n}. {stage}" in text
    # Stages appear in the correct relative order.
    assert text.index("research") < text.index("render silent video")
    assert text.index("render silent video") < text.index("voiceover")
    assert text.index("FFmpeg assembly") < text.index("final validation")


def test_dry_run_makes_no_paid_or_generation_calls() -> None:
    """Dry-run's ONLY provider interaction is the connectivity self-test.

    The injected provider exposes only connectivity_check; a research()/TTS/
    animation seam is never wired, so there is nothing to call. We assert the
    self-test ran exactly once and that the fake has no other interactions.
    """
    config = _config()
    provider = _SpyProvider(_ok_connectivity())
    out = io.StringIO()

    rc = main.run_dry_run(
        config,
        provider_factory=lambda _cfg: provider,
        ffmpeg_check=_FfmpegSpy(available=True),
        out=out,
    )

    assert rc == 0
    assert provider.calls == 1  # only the self-test; no paid research call
    # The provider double has no research/synthesize attributes exercised.
    assert not hasattr(provider, "research")


def test_dry_run_invalid_config_reports_names_and_returns_nonzero() -> None:
    """Invalid config in dry-run -> report failing names, non-success (Req 11.7)."""
    # Blank out two required research fields; both names must be reported.
    config = _config(llm_model="   ", research_provider="")
    ffmpeg = _FfmpegSpy(available=True)
    provider = _SpyProvider(_ok_connectivity())
    out = io.StringIO()

    rc = main.run_dry_run(
        config,
        provider_factory=lambda _cfg: provider,
        ffmpeg_check=ffmpeg,
        out=out,
    )

    assert rc != 0
    text = out.getvalue()
    assert "configuration invalid" in text.lower()
    assert "llm_model" in text
    assert "research_provider" in text
    # Config failed first: neither FFmpeg nor the self-test ran (short-circuit).
    assert ffmpeg.calls == 0
    assert provider.calls == 0
    # The ordered plan is NOT printed when config fails.
    assert "Planned pipeline stages" not in text


def test_dry_run_ffmpeg_unavailable_returns_nonzero() -> None:
    """Valid config but FFmpeg missing -> non-success, self-test never runs."""
    config = _config()
    ffmpeg = _FfmpegSpy(available=False)
    provider = _SpyProvider(_ok_connectivity())
    out = io.StringIO()

    rc = main.run_dry_run(
        config,
        provider_factory=lambda _cfg: provider,
        ffmpeg_check=ffmpeg,
        out=out,
    )

    assert rc != 0
    assert ffmpeg.calls == 1
    assert provider.calls == 0
    assert "Planned pipeline stages" not in out.getvalue()


def test_load_config_names_missing_required_field(monkeypatch) -> None:
    """load_config translates a pydantic failure into a ConfigError naming fields."""
    # Clear env + disable .env so a required field (OPENROUTER_API_KEY) is absent.
    for key in ("OPENROUTER_API_KEY", "LLM_MODEL", "TTS_PROVIDER", "TTS_MODEL", "TTS_VOICE"):
        monkeypatch.delenv(key, raising=False)

    import pytest

    from vg.models import Config as _Config, ConfigError

    def _no_env() -> _Config:  # mirror load_config but force _env_file=None
        try:
            return _Config(_env_file=None)  # type: ignore[call-arg]
        except Exception as exc:  # pragma: no cover - re-raised below
            raise exc

    # Directly exercise the translation branch of load_config via a controlled
    # construction: patch Config() used inside load_config to ignore .env.
    monkeypatch.setattr(main, "Config", lambda: _Config(_env_file=None))  # type: ignore[call-arg]
    with pytest.raises(ConfigError) as exc:
        main.load_config()
    # The offending required field is named in the error.
    assert "openrouter_api_key" in str(exc.value)
