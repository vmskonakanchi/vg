"""Requirement 13 approval-branch and resume integration coverage.

Feature: engineering-video-generator, task 14.5
Validates: Requirements 13.1, 13.2, 13.3, 13.4, 13.5

This file provides the Requirement 13 "integration of branches" coverage at the
ORCHESTRATION level, driving the already-implemented ``run_produce`` /
``run_render`` / ``run_voice`` (vg.main) plus the REAL ``assemble`` seam with
FAKES and patched subprocesses so zero paid/network/subprocess calls escape
(Req 13.4) and the autouse no-unmocked-call guard (conftest.py, task 15.2) is
respected (Req 13.5).

Each test is deterministic (Req 13.1) and asserts BOTH:

- the correct branch outcome -- proceed vs stop (Req 13.3); and
- the expected artifact state -- written vs preserved/not-written (Req 13.2),

for the five scenarios named by task 14.5:

1. video approval vs rejection,
2. voiceover approval vs rejection (audio gate),
3. audio/video duration mismatch (via the REAL ``assemble`` path),
4. FFmpeg assembly failure (via the REAL ``assemble`` path),
5. correct resume behavior (reuse valid upstream, stop+preserve on missing/
   invalid), and
6. zero paid calls -- constructing a provider without an injected fake client
   trips the conftest guard, proving any unmocked external call fails the suite
   (Req 13.4, 13.5).

There is intentional, focused overlap with test_run_produce.py /
test_resume_commands.py / test_video_gate.py / test_audio_gate.py, but every
assertion here is tied explicitly to Requirement 13's proceed-vs-stop and
artifact-state contract.
"""
from __future__ import annotations

import io
from pathlib import Path

import pytest
from pydantic import SecretStr

from vg.models import (
    AssemblyResult,
    AudioGateDecision,
    AudioGateResult,
    Config,
    FinalValidation,
    JobPaths,
    RenderResult,
    ResearchResult,
    Scene,
    Script,
    Source,
    VideoGateDecision,
    VideoGateResult,
)
import vg.main as main


# --------------------------------------------------------------------------- #
# builders / fakes (reused from the test_run_produce / test_resume patterns)
# --------------------------------------------------------------------------- #


def _config(tmp_path: Path, **overrides: object) -> Config:
    """Build a fully-specified Config with output_dir under tmp_path.

    Uses ``_env_file=None`` so the real environment/.env is never read, and
    supplies every required field so Config validation passes without touching
    anything outside the temp dir.
    """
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


def _ok_early_checks(config, *, stage="research", **_kw):
    """Early-checks seam that always passes (no real FFmpeg/network)."""
    return main.EarlyCheckResult(ok=True, failed_stage=None, detail=None, connectivity=None)


class _RenderOk:
    """Stand-in RenderResult with success True (initial render succeeds)."""

    success = True
    failed_phase = None
    error_detail = None
    output_path = Path("video_silent.mp4")


class _Recorder:
    """Records the ordered pipeline steps so proceed-vs-stop is observable.

    Each worker seam appends a marker and, where relevant, writes its artifact
    so artifact-state assertions (written vs preserved/not-written) are
    meaningful (Req 13.2).
    """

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
        # Write the silent video so downstream artifact-state checks are real.
        (Path(output_dir) / "video_silent.mp4").write_bytes(b"\x00video")
        return _RenderOk()

    def voiceover(self, script, output_dir, provider, config):
        self.events.append("voiceover")
        wav = Path(output_dir) / "voiceover.wav"
        wav.write_bytes(b"RIFFfake")
        return wav

    def assemble(self, job, sync_tolerance_s):
        self.events.append("assemble")
        job.final_mp4.write_bytes(b"\x00final")
        return AssemblyResult(success=True, output_path=job.final_mp4, detail=None)

    def validate_final(self, path, *_a, **_kw):
        self.events.append("validate_final")
        return FinalValidation(
            success=True, has_video_stream=True, has_audio_stream=True, detail=None
        )


def _approve_video(video_path, **_kw):
    return VideoGateResult(decision=VideoGateDecision.APPROVED)


def _reject_video(video_path, **_kw):
    return VideoGateResult(decision=VideoGateDecision.REJECTED, message="rejected by reviewer")


def _approve_audio(audio_path, regenerate, **_kw):
    return AudioGateResult(
        decision=AudioGateDecision.APPROVED, audio_path=audio_path, cycles_used=0
    )


def _not_obtained_audio(audio_path, regenerate, **_kw):
    # Mirrors the audio gate exhausting its 3 cycles without an APPROVE (Req 6.7).
    return AudioGateResult(
        decision=AudioGateDecision.NOT_OBTAINED,
        audio_path=audio_path,
        message="approval not obtained after 3 cycles",
        cycles_used=3,
    )


def _run_produce(config, out, rec, *, video_gate, audio_gate, **overrides):
    """Invoke run_produce wiring every seam to the recorder/fakes."""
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


def _job_with_media_inputs(config: Config, job_id: str = "20250101T000000Z-tcp") -> JobPaths:
    """Resolve a job and write the two REAL assembly inputs (non-empty)."""
    job = main.resolve_job_paths(job_id, config.output_dir)
    job.root.mkdir(parents=True, exist_ok=True)
    job.video_silent.write_bytes(b"\x00video")
    job.voiceover_wav.write_bytes(b"\x00audio")
    return job


# --------------------------------------------------------------------------- #
# 1. VIDEO APPROVAL vs REJECTION (Req 13.3; proceed vs stop + preserve)
# --------------------------------------------------------------------------- #


def test_req13_video_approve_proceeds_to_voiceover(tmp_path: Path) -> None:
    """APPROVE at the video gate -> run_produce PROCEEDS to voiceover (Req 13.3).

    Proceed branch: the voiceover seam IS invoked, the pipeline reaches success,
    and both the silent video and the voiceover artifacts are written (Req 13.2).
    """
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()

    rc = _run_produce(config, out, rec, video_gate=_approve_video, audio_gate=_approve_audio)

    assert rc == 0
    # Proceed branch (Req 13.3): voiceover WAS invoked after the video APPROVE.
    assert "voiceover" in rec.events
    assert rec.events.index("render") < rec.events.index("voiceover")
    # Artifact state (Req 13.2): both artifacts were written on the proceed path.
    job_dir = next(config.output_dir.iterdir())
    assert (job_dir / "video_silent.mp4").is_file()
    assert (job_dir / "voiceover.wav").is_file()


def test_req13_video_reject_stops_before_voiceover_and_preserves(tmp_path: Path) -> None:
    """REJECT at the video gate -> STOP before voiceover, non-zero, preserve (Req 13.2, 13.3).

    Stop branch: the voiceover seam is NEVER invoked (Req 4.3), the command
    returns non-zero, and the already-rendered silent video is PRESERVED while
    the voiceover artifact is NOT written (Req 13.2).
    """
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()

    rc = _run_produce(config, out, rec, video_gate=_reject_video, audio_gate=_approve_audio)

    # Stop branch (Req 13.3): non-zero return with an observable message.
    assert rc != 0
    assert "video not approved" in out.getvalue()
    # The Voice_Module was NOT invoked (Req 4.3 / 13.3).
    assert "voiceover" not in rec.events
    assert "assemble" not in rec.events
    # Artifact state (Req 13.2): rendered video preserved, no voiceover written.
    job_dir = next(config.output_dir.iterdir())
    assert (job_dir / "video_silent.mp4").is_file()
    assert not (job_dir / "voiceover.wav").exists()


# --------------------------------------------------------------------------- #
# 2. VOICEOVER APPROVAL vs REJECTION at the AUDIO gate (Req 13.3)
# --------------------------------------------------------------------------- #


def test_req13_audio_approve_proceeds_to_assembly(tmp_path: Path) -> None:
    """Audio APPROVE -> PROCEEDS to assembly (assemble invoked), rc 0 (Req 13.3).

    Proceed branch: the assemble seam IS invoked and the final artifact is
    written (Req 13.2).
    """
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()

    rc = _run_produce(config, out, rec, video_gate=_approve_video, audio_gate=_approve_audio)

    assert rc == 0
    # Proceed branch (Req 13.3): assembly ran after the audio APPROVE.
    assert "assemble" in rec.events
    assert rec.events.index("voiceover") < rec.events.index("assemble")
    # Artifact state (Req 13.2): final.mp4 was written on the proceed path.
    job_dir = next(config.output_dir.iterdir())
    assert (job_dir / "final.mp4").is_file()


def test_req13_audio_not_obtained_stops_before_assembly_and_preserves(tmp_path: Path) -> None:
    """Audio NOT_OBTAINED -> STOP before assembly, non-zero, latest audio preserved.

    Stop branch (Req 13.3): the assemble seam is NEVER invoked (Req 6.7), the
    command returns non-zero, and the latest voiceover.wav is PRESERVED while no
    final.mp4 is written (Req 13.2).
    """
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()

    rc = _run_produce(config, out, rec, video_gate=_approve_video, audio_gate=_not_obtained_audio)

    assert rc != 0
    assert "approval not obtained" in out.getvalue()
    # Voiceover ran, but assembly / final validation did NOT (Req 6.7 / 13.3).
    assert "voiceover" in rec.events
    assert "assemble" not in rec.events
    assert "validate_final" not in rec.events
    # Artifact state (Req 13.2): latest audio preserved, no final.mp4 written.
    job_dir = next(config.output_dir.iterdir())
    assert (job_dir / "voiceover.wav").is_file()
    assert not (job_dir / "final.mp4").exists()


# --------------------------------------------------------------------------- #
# 3. AUDIO/VIDEO DURATION MISMATCH via the REAL assemble path (Req 13.1, 13.2)
# --------------------------------------------------------------------------- #


def test_req13_duration_mismatch_real_assemble_stops_without_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REAL ``assemble`` detects a duration mismatch -> success False, no ffmpeg.

    Drives the real ``assemble`` seam (Req 13.1, deterministic) with
    ``probe_duration`` patched to out-of-tolerance durations: assembly STOPS,
    returns ``success=False`` naming the mismatch WITHOUT truncating narration,
    never invokes ffmpeg, and preserves both inputs with no final.mp4 (Req 13.2).
    """
    config = _config(tmp_path, sync_tolerance_s=2.0)
    job = _job_with_media_inputs(config)

    # Out-of-tolerance: narration 20s vs video 10s (|diff| 10s > 2.0s tolerance).
    def _probe(path, timeout_s: int = 60):
        return 10.0 if Path(path).name == "video_silent.mp4" else 20.0

    monkeypatch.setattr(main, "probe_duration", _probe)
    # ffmpeg must NOT run when the sync gate fails first.
    monkeypatch.setattr(
        main.subprocess,
        "run",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("ffmpeg must not run on a duration mismatch")
        ),
    )

    result = main.assemble(job, config.sync_tolerance_s)

    # Stop branch (Req 13.1/13.2): no success, mismatch named, no truncation.
    assert result.success is False
    assert result.output_path is None
    assert "mismatch" in (result.detail or "").lower()
    assert "not truncated" in (result.detail or "").lower()
    # Artifact state (Req 13.2): inputs preserved, no final.mp4 produced.
    assert job.video_silent.is_file()
    assert job.voiceover_wav.is_file()
    assert not job.final_mp4.exists()


def test_req13_duration_mismatch_stops_produce_before_final_validation(tmp_path: Path) -> None:
    """A mismatch surfaced by assemble stops run_produce with non-zero (Req 13.3).

    An injected ``assemble_fn`` reporting a duration mismatch (success False)
    stops the pipeline before final validation; the command returns non-zero and
    no final validation runs (Req 13.2 inputs preserved by the real policy).
    """
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()

    def _mismatch_assemble(job, sync_tolerance_s):
        rec.events.append("assemble")
        return AssemblyResult(
            success=False,
            output_path=None,
            detail="Duration mismatch: narration 20.000s vs video 10.000s; not truncated.",
        )

    rc = _run_produce(
        config, out, rec,
        video_gate=_approve_video, audio_gate=_approve_audio,
        assemble_fn=_mismatch_assemble,
    )

    assert rc != 0
    assert "assembly failed" in out.getvalue()
    assert "Duration mismatch" in out.getvalue()
    # No final validation on the stop branch (Req 13.3).
    assert "validate_final" not in rec.events
    # The silent video + voiceover inputs are preserved (Req 13.2).
    job_dir = next(config.output_dir.iterdir())
    assert (job_dir / "video_silent.mp4").is_file()
    assert (job_dir / "voiceover.wav").is_file()
    assert not (job_dir / "final.mp4").exists()


# --------------------------------------------------------------------------- #
# 4. FFMPEG ASSEMBLY FAILURE via the REAL assemble path (Req 13.1, 13.2)
# --------------------------------------------------------------------------- #


def test_req13_ffmpeg_assembly_failure_real_assemble_preserves_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REAL ``assemble`` with durations in tolerance but ffmpeg exit!=0 fails.

    Patches ``probe_duration`` within tolerance and ``subprocess.run`` to return
    a non-zero exit: the real ``assemble`` returns ``success=False``, preserves
    both inputs, writes no final.mp4, and does NOT report success (Req 13.2).
    """
    config = _config(tmp_path, sync_tolerance_s=2.0)
    job = _job_with_media_inputs(config)

    # In tolerance: 10.0 vs 10.5 (|diff| 0.5s <= 2.0s), so the sync gate passes
    # and the ffmpeg invocation is reached and fails.
    def _probe(path, timeout_s: int = 60):
        return 10.0 if Path(path).name == "video_silent.mp4" else 10.5

    monkeypatch.setattr(main, "probe_duration", _probe)

    class _Completed:
        returncode = 1
        stdout = ""
        stderr = "ffmpeg: boom"

    def _run(args, **kwargs):
        assert isinstance(args, list), "ffmpeg must be invoked with an argument list"
        return _Completed()

    monkeypatch.setattr(main.subprocess, "run", _run)

    result = main.assemble(job, config.sync_tolerance_s)

    # Stop branch (Req 13.1/13.2): failure reported, no success, exit code named.
    assert result.success is False
    assert result.output_path is None
    assert "exit code 1" in (result.detail or "")
    # Artifact state (Req 13.2): inputs preserved, no final.mp4 produced.
    assert job.video_silent.is_file()
    assert job.voiceover_wav.is_file()
    assert not job.final_mp4.exists()


# --------------------------------------------------------------------------- #
# 5. CORRECT RESUME BEHAVIOR (Req 13.1): reuse valid upstream, stop+preserve
# --------------------------------------------------------------------------- #


def _write_research_artifacts(job: JobPaths) -> None:
    """Write REAL, valid research.md / sources.json / script.json for ``job``."""
    job.root.mkdir(parents=True, exist_ok=True)
    result = _research_result()
    job.research_md.write_text(result.research_md, encoding="utf-8")
    sources_payload = "[" + ",".join(s.model_dump_json() for s in result.sources) + "]"
    job.sources_json.write_text(sources_payload, encoding="utf-8")
    job.script_json.write_text(result.script.model_dump_json(), encoding="utf-8")


def _render_ok(**_kw) -> RenderResult:
    return RenderResult(
        success=True,
        output_path=Path("video_silent.mp4"),
        checks=[],
        attempts=1,
        failed_phase=None,
        error_detail=None,
    )


@pytest.fixture
def media_validity_by_existence(monkeypatch):
    """Decide MEDIA artifact validity by existence+nonempty (no real ffprobe).

    JSON/TEXT/PYTHON artifacts keep their real validity rule; only the
    ffprobe-backed media checks are decided by "exists and non-empty" so no real
    ffprobe subprocess runs while the resume branches are exercised (Req 13.4).
    """
    _media_fields = {"video_silent", "final_mp4", "voiceover_wav"}
    real_is_valid = main.artifact_is_valid

    def _patched(job: JobPaths, field: str) -> bool:
        if field in _media_fields:
            path = getattr(job, field)
            try:
                return path.is_file() and path.stat().st_size > 0
            except OSError:
                return False
        return real_is_valid(job, field)

    monkeypatch.setattr(main, "artifact_is_valid", _patched)
    return _patched


def test_req13_resume_render_reuses_valid_upstream_and_proceeds(tmp_path: Path) -> None:
    """run_render PROCEEDS when upstream research is valid, reusing it (Req 13.1).

    Proceed branch: research is REUSED (never regenerated -- there is no research
    seam), generation + render run, and video_silent.mp4 is written (Req 13.2).
    """
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    _write_research_artifacts(job)

    gen_calls: list[ResearchResult] = []

    def _fake_generate(research, output_dir, provider, config, **_kw):
        gen_calls.append(research)
        path = Path(output_dir) / "animation.py"
        path.write_text("from manim import Scene\n", encoding="utf-8")
        return path

    def _fake_render(animation_path, output_dir, config, *, provider=None, **_kw):
        (Path(output_dir) / "video_silent.mp4").write_bytes(b"video-bytes")
        return _render_ok()

    rc = main.run_render(
        job_id, config,
        llm_provider=object(),
        generate_animation_fn=_fake_generate,
        render_fn=_fake_render,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc == 0
    # Proceed branch (Req 13.1): the reused research was fed to generation.
    assert len(gen_calls) == 1
    assert gen_calls[0].sources[0].id == "s1"
    assert "reusing valid research artifacts" in out.getvalue()
    # Artifact state (Req 13.2): the silent video was written.
    assert job.video_silent.is_file()


def test_req13_resume_render_stops_naming_missing_upstream_and_preserves(tmp_path: Path) -> None:
    """run_render STOPS naming a missing upstream artifact, preserving others.

    Stop branch (Req 13.1/13.3): a missing script.json stops the resume before
    any generation, the specific artifact is named, and the remaining valid
    artifacts are PRESERVED while no video is produced (Req 13.2).
    """
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    _write_research_artifacts(job)
    # Remove ONLY script.json; research.md + sources.json remain valid.
    job.script_json.unlink()

    gen_calls: list[int] = []

    def _spy_generate(research, output_dir, provider, config, **_kw):
        gen_calls.append(1)
        return Path(output_dir) / "animation.py"

    rc = main.run_render(
        job_id, config,
        llm_provider=object(),
        generate_animation_fn=_spy_generate,
        render_fn=_render_ok,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc != 0
    # Stop branch (Req 13.3): generation never ran; the artifact is NAMED.
    assert gen_calls == []
    text = out.getvalue()
    assert "script_json" in text
    assert "missing" in text
    # Artifact state (Req 13.2): remaining valid artifacts preserved, no video.
    assert job.research_md.is_file()
    assert job.sources_json.is_file()
    assert not job.video_silent.exists()


def test_req13_resume_voice_reuses_valid_upstream_and_proceeds(
    tmp_path: Path, media_validity_by_existence
) -> None:
    """run_voice PROCEEDS when script + silent video are valid, reusing them.

    Proceed branch (Req 13.1): the reused Script is loaded and fed to voiceover,
    which writes voiceover.wav (Req 13.2).
    """
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    _write_research_artifacts(job)
    job.video_silent.write_bytes(b"video-bytes")

    voiceover_calls: list[Script] = []

    def _fake_voiceover(script, output_dir, provider, config):
        voiceover_calls.append(script)
        (Path(output_dir) / "voiceover.wav").write_bytes(b"RIFFfake")
        return Path(output_dir) / "voiceover.wav"

    rc = main.run_voice(
        job_id, config,
        tts_provider=object(),
        voiceover_fn=_fake_voiceover,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc == 0
    # Proceed branch (Req 13.1): script reused and voiceover produced.
    assert len(voiceover_calls) == 1
    assert voiceover_calls[0].scenes[0].scene_id == "sc1"
    assert "reusing valid upstream artifacts" in out.getvalue()
    assert job.voiceover_wav.is_file()


def test_req13_resume_voice_stops_naming_invalid_upstream_and_preserves(
    tmp_path: Path, media_validity_by_existence
) -> None:
    """run_voice STOPS naming an INVALID upstream artifact, preserving others.

    Stop branch (Req 13.1/13.3): a corrupt script.json (exists but does not
    validate) stops the resume naming the specific artifact; voiceover never
    runs and the present silent video is PRESERVED with no voiceover written
    (Req 13.2).
    """
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    _write_research_artifacts(job)
    job.video_silent.write_bytes(b"video-bytes")
    # Corrupt script.json so it exists but no longer validates as a Script.
    job.script_json.write_text("{ not a script", encoding="utf-8")

    def _spy_voiceover(script, output_dir, provider, config):
        raise AssertionError("voiceover must not run on invalid upstream")

    rc = main.run_voice(
        job_id, config,
        tts_provider=object(),
        voiceover_fn=_spy_voiceover,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc != 0
    text = out.getvalue()
    assert "script_json" in text
    assert "invalid" in text
    # Artifact state (Req 13.2): present video preserved, no voiceover written.
    assert job.video_silent.is_file()
    assert not job.voiceover_wav.exists()


# --------------------------------------------------------------------------- #
# 6. ZERO PAID CALLS: any unmocked external call fails the suite (Req 13.4, 13.5)
# --------------------------------------------------------------------------- #


def test_req13_provider_without_fake_client_trips_guard(tmp_path: Path) -> None:
    """Constructing a provider without an injected fake client fails the suite.

    The pipeline builds providers lazily; if one were ever constructed without a
    fake client, the conftest autouse guard (task 15.2) raises RuntimeError,
    guaranteeing any UNMOCKED external call fails the suite rather than making a
    paid request (Req 13.4, 13.5). This asserts that guard directly on the
    research provider used by run_produce / run_research.
    """
    from vg.research import OpenRouterLLMProvider

    config = _config(tmp_path)
    with pytest.raises(RuntimeError, match="Unmocked OpenAI client construction"):
        OpenRouterLLMProvider(config)


def test_req13_produce_with_fakes_makes_no_real_client(tmp_path: Path) -> None:
    """A fully-faked run_produce completes WITHOUT constructing any real client.

    Every external seam is injected (providers are plain objects, workers/gates/
    assemble/validate are fakes), so the autouse guard never fires and the run
    reaches success -- demonstrating zero paid calls on the orchestration path
    (Req 13.4, 13.5).
    """
    config = _config(tmp_path)
    out = io.StringIO()
    rec = _Recorder()

    rc = _run_produce(config, out, rec, video_gate=_approve_video, audio_gate=_approve_audio)

    # If any real client had been constructed, the conftest guard would have
    # raised and this would not reach a clean rc 0.
    assert rc == 0
    assert rec.events[-1] == "validate_final"
