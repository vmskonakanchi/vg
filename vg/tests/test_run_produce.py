"""Unit tests for the full `run_produce` pipeline orchestration.

Feature: engineering-video-generator, task 14.3
Validates: Requirements 7.4, 7.5, 7.8

These tests drive `main.run_produce` end to end with FAKE providers, gates, and
worker seams so NO real research/animation/TTS/subprocess/network call ever
happens. They assert the EXACT ordered sequence (Req 7.4) and the
stop/report/preserve policy on any step failure (Req 7.5), including:

- a full happy path (video APPROVE, audio APPROVE) -> returns 0, prints the
  final path + per-check report;
- a render failure -> stops BEFORE the video gate, non-zero, artifacts
  preserved;
- a video REJECT -> stops BEFORE voiceover (Voice_Module never invoked),
  non-zero;
- an audio NOT_OBTAINED -> stops BEFORE assembly (assemble never invoked),
  non-zero;
- an assembly failure -> non-zero;
- a final-validation failure -> non-zero;
- a video REGENERATE cycle -> records feedback, regenerates, and re-gates
  (Req 7.8, 7.9).

Every seam is injected, so this file makes zero paid calls and executes no
generated code.
"""
from __future__ import annotations

import io
from pathlib import Path

from pydantic import SecretStr

from vg.models import (
    AssemblyResult,
    AudioGateDecision,
    AudioGateResult,
    Config,
    FinalValidation,
    ResearchResult,
    Scene,
    Script,
    Source,
    VideoGateDecision,
    VideoGateResult,
)
import vg.main as main


# --------------------------------------------------------------------------- #
# builders / fakes
# --------------------------------------------------------------------------- #


def _config(tmp_path: Path, **overrides: object) -> Config:
    """Build a fully-specified Config pointing output_dir at a temp dir."""
    base: dict[str, object] = dict(
        openrouter_api_key=SecretStr("sk-test"),
        llm_model="some-model:online",
        tts_provider="openrouter",
        tts_model="tts-model",
        tts_voice="voice",
        output_dir=tmp_path / "artifacts",
    )
    base.update(overrides)
    return Config(_env_file=None, **base)  # type: ignore[arg-type]


def _research_result() -> ResearchResult:
    """A minimal valid ResearchResult whose Script has one source-backed scene."""
    source = Source(
        id="s1",
        url="https://docs.example.com/tcp",
        title="TCP docs",
        claims_supported=["TCP is reliable"],
    )
    scene = Scene(
        scene_id="sc1",
        title="Intro",
        narration="TCP provides reliable delivery.",
        visual_description="A packet travels across a link.",
        technical_claims=["TCP is reliable"],
        source_ids=["s1"],
    )
    return ResearchResult(
        research_md="# TCP\nReliable transport.",
        sources=[source],
        script=Script(scenes=[scene]),
    )


class _RenderOk:
    """Stand-in RenderResult with success True."""

    success = True
    failed_phase = None
    error_detail = None
    output_path = Path("video_silent.mp4")


class _RenderFail:
    """Stand-in RenderResult with success False (render phase failed)."""

    success = False
    failed_phase = "render"
    error_detail = "manim exited non-zero"
    output_path = None


def _ok_early_checks(config, *, stage="research", **_kw):
    """Early-checks seam that always passes (no real FFmpeg/network)."""
    return main.EarlyCheckResult(ok=True, failed_stage=None, detail=None, connectivity=None)


class _Recorder:
    """Captures the ordered sequence of pipeline steps for ordering assertions."""

    def __init__(self) -> None:
        self.events: list[str] = []

    def research(self, topic, output_dir, provider, config):
        self.events.append("research")
        return _research_result()

    def generate_animation(self, research, output_dir, provider, config, *, feedback=None):
        self.events.append(f"generate_animation(feedback={feedback!r})")
        return Path(output_dir) / "animation.py"

    def render(self, animation_path, output_dir, config, *, provider=None, **_kw):
        self.events.append("render")
        return _RenderOk()

    def voiceover(self, script, output_dir, provider, config):
        self.events.append("voiceover")
        wav = Path(output_dir) / "voiceover.wav"
        wav.write_bytes(b"RIFFfake")
        return wav

    def assemble(self, job, sync_tolerance_s):
        self.events.append("assemble")
        return AssemblyResult(success=True, output_path=job.final_mp4, detail=None)

    def validate_final(self, path, *_a, **_kw):
        self.events.append("validate_final")
        return FinalValidation(
            success=True, has_video_stream=True, has_audio_stream=True, detail=None
        )


def _approve_video(video_path, **_kw):
    return VideoGateResult(decision=VideoGateDecision.APPROVED)


def _reject_video(video_path, **_kw):
    return VideoGateResult(decision=VideoGateDecision.REJECTED, message="rejected")


def _approve_audio(audio_path, regenerate, **_kw):
    return AudioGateResult(
        decision=AudioGateDecision.APPROVED, audio_path=audio_path, cycles_used=0
    )


def _not_obtained_audio(audio_path, regenerate, **_kw):
    return AudioGateResult(
        decision=AudioGateDecision.NOT_OBTAINED,
        audio_path=audio_path,
        message="approval not obtained",
        cycles_used=3,
    )


def _run(config, out, rec, *, video_gate, audio_gate, **overrides):
    """Invoke run_produce wiring all seams to the recorder/fakes."""
    kwargs = dict(
        llm_provider=object(),
        tts_provider=object(),
        research_fn=rec.research,
        generate_animation_fn=rec.generate_animation,
        render_fn=rec.render,
        voiceover_fn=rec.voiceover,
        video_gate=video_gate,
        audio_gate=audio_gate,
        assemble_fn=rec.assemble,
        validate_final_fn=rec.validate_final,
        early_checks_fn=_ok_early_checks,
        out=out,
    )
    kwargs.update(overrides)
    return main.run_produce("TCP congestion control", config, **kwargs)


# --------------------------------------------------------------------------- #
# happy path (Req 7.4, 7.7)
# --------------------------------------------------------------------------- #


def test_happy_path_runs_exact_order_and_prints_report(tmp_path: Path) -> None:
    """APPROVE video + APPROVE audio -> rc 0, exact order, final path + report."""
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()

    rc = _run(config, out, rec, video_gate=_approve_video, audio_gate=_approve_audio)

    assert rc == 0
    # Exact ordered sequence (Req 7.4): a fast PREVIEW render for the gate, then
    # after approval a FINAL full-quality render, before voiceover/assembly.
    assert rec.events == [
        "research",
        "generate_animation(feedback=None)",
        "render",
        "render",
        "voiceover",
        "assemble",
        "validate_final",
    ]
    text = out.getvalue()
    # The absolute final.mp4 path and the per-check pass report are printed.
    assert "final.mp4" in text
    assert "Final validation: PASS" in text
    assert "[PASS] has audio stream" in text
    # The Job_Directory was created under the configured output dir.
    assert (config.output_dir).exists()


def test_early_check_failure_creates_no_job_dir(tmp_path: Path) -> None:
    """A failed pre-flight stops before any Job_Directory / paid work (Req 7.5)."""
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()

    def _bad_early(config, *, stage="research", **_kw):
        return main.EarlyCheckResult(
            ok=False, failed_stage="ffmpeg", detail="no ffmpeg", connectivity=None
        )

    rc = _run(
        config, out, rec,
        video_gate=_approve_video, audio_gate=_approve_audio,
        early_checks_fn=_bad_early,
    )

    assert rc == 2
    # No research (or any later step) ran, and no artifacts dir was created.
    assert rec.events == []
    assert not config.output_dir.exists()
    assert "pre-flight check failed" in out.getvalue()


# --------------------------------------------------------------------------- #
# render failure -> stop BEFORE the video gate (Req 7.5)
# --------------------------------------------------------------------------- #


def test_render_failure_stops_before_video_gate(tmp_path: Path) -> None:
    """A render failure stops before the video gate, non-zero, preserves job dir."""
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()
    gate_calls: list[int] = []

    def _spy_video_gate(video_path, **_kw):
        gate_calls.append(1)
        return VideoGateResult(decision=VideoGateDecision.APPROVED)

    def _failing_render(animation_path, output_dir, config, *, provider=None, **_kw):
        rec.events.append("render")
        return _RenderFail()

    rc = _run(
        config, out, rec,
        video_gate=_spy_video_gate, audio_gate=_approve_audio,
        render_fn=_failing_render,
    )

    assert rc == 1
    # The video gate was never reached; voiceover/assembly never ran.
    assert gate_calls == []
    assert "voiceover" not in rec.events
    assert "assemble" not in rec.events
    # Job directory (artifacts) is preserved for inspection.
    assert config.output_dir.exists()
    assert "render failed" in out.getvalue()


# --------------------------------------------------------------------------- #
# video REJECT -> stop BEFORE voiceover (Voice_Module not invoked) (Req 4.3)
# --------------------------------------------------------------------------- #


def test_video_reject_stops_before_voiceover(tmp_path: Path) -> None:
    """A video REJECT stops before the Voice_Module is ever invoked (Req 4.3)."""
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()

    rc = _run(config, out, rec, video_gate=_reject_video, audio_gate=_approve_audio)

    assert rc == 1
    # Research/generate/render ran, but voiceover and assembly did NOT.
    assert "render" in rec.events
    assert "voiceover" not in rec.events
    assert "assemble" not in rec.events
    assert "video not approved" in out.getvalue()


def test_video_timeout_stops_before_voiceover(tmp_path: Path) -> None:
    """A video TIMEOUT is not an approval and stops before voiceover (Req 4.8)."""
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()

    def _timeout_video(video_path, **_kw):
        return VideoGateResult(decision=VideoGateDecision.TIMED_OUT, message="timed out")

    rc = _run(config, out, rec, video_gate=_timeout_video, audio_gate=_approve_audio)

    assert rc == 1
    assert "voiceover" not in rec.events


# --------------------------------------------------------------------------- #
# audio NOT_OBTAINED -> stop BEFORE assembly (assemble not invoked) (Req 6.7)
# --------------------------------------------------------------------------- #


def test_audio_not_obtained_stops_before_assembly(tmp_path: Path) -> None:
    """Audio approval not obtained -> assembly never runs, non-zero (Req 6.7)."""
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()

    rc = _run(
        config, out, rec,
        video_gate=_approve_video, audio_gate=_not_obtained_audio,
    )

    assert rc == 1
    # Voiceover ran, but assembly and final validation did NOT.
    assert "voiceover" in rec.events
    assert "assemble" not in rec.events
    assert "validate_final" not in rec.events
    assert "approval not obtained" in out.getvalue()


# --------------------------------------------------------------------------- #
# assembly failure -> non-zero (Req 8)
# --------------------------------------------------------------------------- #


def test_assembly_failure_returns_nonzero(tmp_path: Path) -> None:
    """An assembly failure stops with non-zero and no final validation (Req 8)."""
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()

    def _failing_assemble(job, sync_tolerance_s):
        rec.events.append("assemble")
        return AssemblyResult(success=False, output_path=None, detail="duration mismatch")

    rc = _run(
        config, out, rec,
        video_gate=_approve_video, audio_gate=_approve_audio,
        assemble_fn=_failing_assemble,
    )

    assert rc == 1
    assert "validate_final" not in rec.events
    assert "assembly failed" in out.getvalue()


# --------------------------------------------------------------------------- #
# final-validation failure -> non-zero (Req 9.3)
# --------------------------------------------------------------------------- #


def test_final_validation_failure_returns_nonzero(tmp_path: Path) -> None:
    """A final-validation failure reports the failing check, non-zero (Req 9.3)."""
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()

    def _failing_validate(path, *_a, **_kw):
        rec.events.append("validate_final")
        return FinalValidation(
            success=False,
            has_video_stream=True,
            has_audio_stream=False,
            detail="has audio stream failed: no audio stream found.",
        )

    rc = _run(
        config, out, rec,
        video_gate=_approve_video, audio_gate=_approve_audio,
        validate_final_fn=_failing_validate,
    )

    assert rc == 1
    assert "final validation failed" in out.getvalue()
    assert "no audio stream" in out.getvalue()


# --------------------------------------------------------------------------- #
# voiceover failure -> stop before audio gate (Req 7.5)
# --------------------------------------------------------------------------- #


def test_voiceover_failure_stops_before_audio_gate(tmp_path: Path) -> None:
    """A voiceover error stops before the audio gate/assembly, non-zero."""
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()
    audio_calls: list[int] = []

    def _spy_audio_gate(audio_path, regenerate, **_kw):
        audio_calls.append(1)
        return AudioGateResult(decision=AudioGateDecision.APPROVED, audio_path=audio_path)

    def _failing_voiceover(script, output_dir, provider, config):
        rec.events.append("voiceover")
        raise RuntimeError("TTS provider failed")

    rc = _run(
        config, out, rec,
        video_gate=_approve_video, audio_gate=_spy_audio_gate,
        voiceover_fn=_failing_voiceover,
    )

    assert rc == 1
    assert audio_calls == []
    assert "assemble" not in rec.events
    assert "voiceover generation failed" in out.getvalue()


# --------------------------------------------------------------------------- #
# video REGENERATE -> records feedback, regenerates, re-gates (Req 7.8, 7.9)
# --------------------------------------------------------------------------- #


def test_video_regenerate_records_feedback_and_regenerates(tmp_path: Path) -> None:
    """REVISE+feedback regenerates the animation then re-gates (Req 7.8, 7.9)."""
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()

    # First gate call -> REGENERATE with feedback; second -> APPROVE.
    gate_outcomes = iter([
        VideoGateResult(decision=VideoGateDecision.REGENERATE, feedback="make it clearer"),
        VideoGateResult(decision=VideoGateDecision.APPROVED),
    ])

    def _scripted_video_gate(video_path, **_kw):
        return next(gate_outcomes)

    # Render writes a DIFFERENT video each call so content_changed sees a change
    # and re-approval is required (Req 7.9).
    render_calls = {"n": 0}

    def _changing_render(animation_path, output_dir, config, *, provider=None, **_kw):
        rec.events.append("render")
        render_calls["n"] += 1
        video = Path(output_dir) / "video_silent.mp4"
        video.write_bytes(b"frame-%d" % render_calls["n"])
        return _RenderOk()

    rc = _run(
        config, out, rec,
        video_gate=_scripted_video_gate, audio_gate=_approve_audio,
        render_fn=_changing_render,
    )

    assert rc == 0
    # The REVISE feedback was threaded into the regeneration call (Req 7.8).
    assert "generate_animation(feedback='make it clearer')" in rec.events
    # Three renders happened: initial PREVIEW + regeneration PREVIEW + the FINAL
    # full-quality render after approval, then the pipeline completed.
    assert rec.events.count("render") == 3
    assert rec.events[-1] == "validate_final"
