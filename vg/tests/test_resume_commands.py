"""Unit tests for the resume commands: run_research / run_render / run_voice.

Feature: engineering-video-generator, task 14.4
Validates: Requirements 10.5, 10.6

These tests drive ``main.run_research``, ``main.run_render``, and
``main.run_voice`` with FAKE providers and worker seams so NO real
research/animation/TTS/subprocess/network call ever happens. They assert:

- run_research: happy path creates a job dir, runs research (a fake research_fn
  writes the 3 artifacts), returns 0, and prints the job id + artifact paths; an
  early-check failure returns non-zero and creates NO job dir.
- run_render: with valid upstream research artifacts present on disk it REUSES
  them (research is NEVER regenerated -- there is no research seam to call) and
  runs generate + render, returning 0; a MISSING/invalid upstream artifact STOPS
  naming the specific artifact, returns non-zero, and preserves existing
  artifacts (Req 10.5, 10.6).
- run_voice: with valid upstream (``script.json`` + ``video_silent.mp4``) it runs
  voiceover and returns 0; a missing/invalid upstream STOPS naming it, non-zero,
  preserving existing artifacts (Req 10.5, 10.6).

For the "valid upstream" cases the research JSON artifacts are REAL, small, and
valid on disk (a valid ``sources.json`` list[Source] and ``script.json`` Script,
plus a non-empty ``research.md``). Media validity (``video_silent.mp4``) is NOT
checked with a real ffprobe: ``main.artifact_is_valid`` is monkeypatched so the
media artifact's validity is decided by whether the file exists and is non-empty,
keeping the suite free of any real ffprobe subprocess while still exercising the
"present/valid vs missing" resume branches.
"""
from __future__ import annotations

import io
from pathlib import Path

import pytest
from pydantic import SecretStr

from vg.models import (
    Config,
    RenderResult,
    ResearchResult,
    Scene,
    Script,
    Source,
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


def _write_research_artifacts(job: main.JobPaths) -> ResearchResult:
    """Write REAL, valid research.md / sources.json / script.json for ``job``.

    Mirrors how the research stage serializes its three artifacts so the resume
    upstream check sees genuinely valid artifacts: ``sources.json`` is a JSON
    array of Source dumps (parses via the list[Source] adapter) and
    ``script.json`` is a dumped Script (parses via Script.model_validate_json).
    """
    job.root.mkdir(parents=True, exist_ok=True)
    result = _research_result()
    job.research_md.write_text(result.research_md, encoding="utf-8")
    sources_payload = "[" + ",".join(s.model_dump_json() for s in result.sources) + "]"
    job.sources_json.write_text(sources_payload, encoding="utf-8")
    job.script_json.write_text(result.script.model_dump_json(), encoding="utf-8")
    return result


def _ok_early_checks(config, *, stage="research", **_kw):
    """Early-checks seam that always passes (no real FFmpeg/network)."""
    return main.EarlyCheckResult(ok=True, failed_stage=None, detail=None, connectivity=None)


def _bad_early_checks(config, *, stage="research", **_kw):
    """Early-checks seam that always fails at the FFmpeg stage."""
    return main.EarlyCheckResult(
        ok=False, failed_stage="ffmpeg", detail="no ffmpeg", connectivity=None
    )


def _render_ok(**_kw) -> RenderResult:
    return RenderResult(
        success=True,
        output_path=Path("video_silent.mp4"),
        checks=[],
        attempts=1,
        failed_phase=None,
        error_detail=None,
    )


def _render_fail(**_kw) -> RenderResult:
    return RenderResult(
        success=False,
        output_path=None,
        checks=[],
        attempts=3,
        failed_phase="render",
        error_detail="manim exited non-zero",
    )


@pytest.fixture
def media_validity_by_existence(monkeypatch):
    """Patch artifact_is_valid so MEDIA artifacts validate by existence+nonempty.

    JSON/TEXT/PYTHON artifacts keep their real validity rule (so a genuinely
    valid script.json still has to parse); only the ffprobe-backed media checks
    (video_silent/final_mp4/voiceover_wav) are decided by "file exists and is
    non-empty" so no real ffprobe subprocess runs. This isolates the resume
    branch logic from the media toolchain.
    """
    _media_fields = {"video_silent", "final_mp4", "voiceover_wav"}
    real_is_valid = main.artifact_is_valid

    def _patched(job: main.JobPaths, field: str) -> bool:
        if field in _media_fields:
            path = getattr(job, field)
            try:
                return path.is_file() and path.stat().st_size > 0
            except OSError:
                return False
        return real_is_valid(job, field)

    monkeypatch.setattr(main, "artifact_is_valid", _patched)
    return _patched


# --------------------------------------------------------------------------- #
# run_research (Req 7.1): research-only entry point
# --------------------------------------------------------------------------- #


def test_run_research_happy_path_creates_job_and_runs_research(tmp_path: Path) -> None:
    """research creates a job dir, runs research (writes 3 artifacts), returns 0."""
    config = _config(tmp_path)
    out = io.StringIO()
    captured: dict[str, object] = {}

    def _fake_research(topic, output_dir, provider, config):
        captured["topic"] = topic
        job_root = Path(output_dir)
        # The real research stage writes exactly these three artifacts.
        (job_root / "research.md").write_text("# T\nbody", encoding="utf-8")
        (job_root / "sources.json").write_text("[]", encoding="utf-8")
        (job_root / "script.json").write_text("{}", encoding="utf-8")
        return _research_result()

    rc = main.run_research(
        "TCP congestion control",
        config,
        llm_provider=object(),
        research_fn=_fake_research,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc == 0
    assert captured["topic"] == "TCP congestion control"
    # A job directory was created under the configured output dir with the three
    # research artifacts written by the research stage.
    job_dirs = list(config.output_dir.iterdir())
    assert len(job_dirs) == 1
    job_dir = job_dirs[0]
    assert (job_dir / "research.md").is_file()
    assert (job_dir / "sources.json").is_file()
    assert (job_dir / "script.json").is_file()
    text = out.getvalue()
    # The job id and the three artifact locations are printed.
    assert job_dir.name in text
    assert "research.md" in text
    assert "sources.json" in text
    assert "script.json" in text


def test_run_research_early_check_failure_creates_no_job_dir(tmp_path: Path) -> None:
    """An early-check failure returns non-zero and creates NO job directory."""
    config = _config(tmp_path)
    out = io.StringIO()
    research_calls: list[int] = []

    def _spy_research(topic, output_dir, provider, config):
        research_calls.append(1)
        return _research_result()

    rc = main.run_research(
        "TCP",
        config,
        llm_provider=object(),
        research_fn=_spy_research,
        early_checks_fn=_bad_early_checks,
        out=out,
    )

    assert rc == 2
    # Research never ran and no artifacts dir was created.
    assert research_calls == []
    assert not config.output_dir.exists()
    assert "pre-flight check failed" in out.getvalue()


def test_run_research_research_failure_returns_nonzero_preserves_dir(tmp_path: Path) -> None:
    """A research failure stops, returns non-zero, and preserves the job dir."""
    config = _config(tmp_path)
    out = io.StringIO()

    def _failing_research(topic, output_dir, provider, config):
        raise RuntimeError("provider failed")

    rc = main.run_research(
        "TCP",
        config,
        llm_provider=object(),
        research_fn=_failing_research,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc == 1
    # The job directory is preserved even though research failed.
    assert config.output_dir.exists()
    assert "research failed" in out.getvalue()


# --------------------------------------------------------------------------- #
# run_render (Req 10.5, 10.6): resume -> reuse research, generate + render
# --------------------------------------------------------------------------- #


def test_run_render_reuses_research_and_renders(tmp_path: Path) -> None:
    """Valid upstream research -> reuse it (never regenerate) and render, rc 0."""
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    _write_research_artifacts(job)

    gen_calls: list[ResearchResult] = []
    render_calls: list[Path] = []

    def _fake_generate(research, output_dir, provider, config, **_kw):
        gen_calls.append(research)
        path = Path(output_dir) / "animation.py"
        path.write_text("from manim import Scene\n", encoding="utf-8")
        return path

    def _fake_render(animation_path, output_dir, config, *, provider=None, **_kw):
        render_calls.append(animation_path)
        (Path(output_dir) / "video_silent.mp4").write_bytes(b"video-bytes")
        return _render_ok()

    rc = main.run_render(
        job_id,
        config,
        llm_provider=object(),
        generate_animation_fn=_fake_generate,
        render_fn=_fake_render,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc == 0
    # Research was REUSED, not regenerated: the reconstructed ResearchResult was
    # fed to generate_animation, and render produced the silent video.
    assert len(gen_calls) == 1
    reused = gen_calls[0]
    assert isinstance(reused, ResearchResult)
    assert reused.sources[0].id == "s1"
    assert reused.script.scenes[0].scene_id == "sc1"
    assert len(render_calls) == 1
    assert job.video_silent.is_file()
    text = out.getvalue()
    assert "reusing valid research artifacts" in text
    assert "research_md" in text and "sources_json" in text and "script_json" in text


def test_run_render_missing_upstream_stops_naming_artifact(tmp_path: Path) -> None:
    """A MISSING upstream artifact stops naming it, non-zero, preserves others."""
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    _write_research_artifacts(job)
    # Remove ONLY script.json; research.md + sources.json remain valid.
    job.script_json.unlink()

    gen_calls: list[int] = []
    render_calls: list[int] = []

    def _spy_generate(research, output_dir, provider, config, **_kw):
        gen_calls.append(1)
        return Path(output_dir) / "animation.py"

    def _spy_render(animation_path, output_dir, config, *, provider=None, **_kw):
        render_calls.append(1)
        return _render_ok()

    rc = main.run_render(
        job_id,
        config,
        llm_provider=object(),
        generate_animation_fn=_spy_generate,
        render_fn=_spy_render,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc == 1
    # Generation/render never ran because the upstream check stopped first.
    assert gen_calls == []
    assert render_calls == []
    text = out.getvalue()
    # The SPECIFIC missing artifact is named (Req 10.6).
    assert "script_json" in text
    assert "missing" in text
    # Existing artifacts are preserved (Req 10.6).
    assert job.research_md.is_file()
    assert job.sources_json.is_file()
    # No stray video was produced.
    assert not job.video_silent.is_file()


def test_run_render_invalid_upstream_stops_naming_artifact(tmp_path: Path) -> None:
    """An INVALID (unparseable) upstream artifact stops naming it, non-zero."""
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    _write_research_artifacts(job)
    # Corrupt sources.json so it exists but no longer parses as list[Source].
    job.sources_json.write_text("{ this is not valid json", encoding="utf-8")

    def _spy_generate(research, output_dir, provider, config, **_kw):
        raise AssertionError("generate should not be called on invalid upstream")

    rc = main.run_render(
        job_id,
        config,
        llm_provider=object(),
        generate_animation_fn=_spy_generate,
        render_fn=_render_ok,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc == 1
    text = out.getvalue()
    assert "sources_json" in text
    assert "invalid" in text
    # research.md (the earlier upstream artifact) is preserved.
    assert job.research_md.is_file()


def test_run_render_render_failure_returns_nonzero(tmp_path: Path) -> None:
    """A render failure after valid reuse stops with non-zero, preserves dir."""
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    _write_research_artifacts(job)

    def _fake_generate(research, output_dir, provider, config, **_kw):
        return Path(output_dir) / "animation.py"

    rc = main.run_render(
        job_id,
        config,
        llm_provider=object(),
        generate_animation_fn=_fake_generate,
        render_fn=_render_fail,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc == 1
    assert "render failed" in out.getvalue()
    # The reused research artifacts are preserved.
    assert job.research_md.is_file()
    assert job.script_json.is_file()


def test_run_render_early_check_failure_returns_nonzero(tmp_path: Path) -> None:
    """An early-check failure stops before any resume/job work, non-zero."""
    config = _config(tmp_path)
    out = io.StringIO()

    def _spy_generate(research, output_dir, provider, config, **_kw):
        raise AssertionError("generate must not run when early checks fail")

    rc = main.run_render(
        "20250101T000000Z-tcp",
        config,
        llm_provider=object(),
        generate_animation_fn=_spy_generate,
        render_fn=_render_ok,
        early_checks_fn=_bad_early_checks,
        out=out,
    )

    assert rc == 2
    assert "pre-flight check failed" in out.getvalue()


# --------------------------------------------------------------------------- #
# run_voice (Req 10.5, 10.6): resume -> reuse script + silent video, voiceover
# --------------------------------------------------------------------------- #


def test_run_voice_reuses_upstream_and_runs_voiceover(
    tmp_path: Path, media_validity_by_existence
) -> None:
    """Valid upstream (script + silent video) -> run voiceover, rc 0."""
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    _write_research_artifacts(job)
    # A present, non-empty silent video satisfies the patched media validity.
    job.video_silent.write_bytes(b"video-bytes")

    voiceover_calls: list[Script] = []

    def _fake_voiceover(script, output_dir, provider, config):
        voiceover_calls.append(script)
        (Path(output_dir) / "voiceover.wav").write_bytes(b"RIFFfake")
        return Path(output_dir) / "voiceover.wav"

    rc = main.run_voice(
        job_id,
        config,
        tts_provider=object(),
        voiceover_fn=_fake_voiceover,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc == 0
    # The reused Script was loaded from script.json and fed to voiceover.
    assert len(voiceover_calls) == 1
    assert voiceover_calls[0].scenes[0].scene_id == "sc1"
    assert job.voiceover_wav.is_file()
    text = out.getvalue()
    assert "reusing valid upstream artifacts" in text
    assert "script_json" in text and "video_silent" in text


def test_run_voice_missing_video_stops_naming_artifact(
    tmp_path: Path, media_validity_by_existence
) -> None:
    """A missing silent video stops naming it, non-zero, preserves existing."""
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    _write_research_artifacts(job)
    # video_silent.mp4 is intentionally absent -> upstream check must stop on it.

    voiceover_calls: list[int] = []

    def _spy_voiceover(script, output_dir, provider, config):
        voiceover_calls.append(1)
        return Path(output_dir) / "voiceover.wav"

    rc = main.run_voice(
        job_id,
        config,
        tts_provider=object(),
        voiceover_fn=_spy_voiceover,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc == 1
    # Voiceover never ran because the upstream check stopped first.
    assert voiceover_calls == []
    text = out.getvalue()
    assert "video_silent" in text
    assert "missing" in text
    # The valid upstream script is preserved.
    assert job.script_json.is_file()
    assert not job.voiceover_wav.is_file()


def test_run_voice_invalid_script_stops_naming_artifact(
    tmp_path: Path, media_validity_by_existence
) -> None:
    """An invalid script.json (earlier upstream) stops naming it before the video."""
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
        job_id,
        config,
        tts_provider=object(),
        voiceover_fn=_spy_voiceover,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc == 1
    text = out.getvalue()
    # script.json is first in pipeline order, so it is named even though the
    # video is present.
    assert "script_json" in text
    assert "invalid" in text
    # The present video artifact is preserved.
    assert job.video_silent.is_file()


def test_run_voice_voiceover_failure_returns_nonzero(
    tmp_path: Path, media_validity_by_existence
) -> None:
    """A voiceover failure after valid reuse stops with non-zero, preserves dir."""
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    _write_research_artifacts(job)
    job.video_silent.write_bytes(b"video-bytes")

    def _failing_voiceover(script, output_dir, provider, config):
        raise RuntimeError("TTS provider failed")

    rc = main.run_voice(
        job_id,
        config,
        tts_provider=object(),
        voiceover_fn=_failing_voiceover,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc == 1
    assert "voiceover generation failed" in out.getvalue()
    # Upstream artifacts are preserved.
    assert job.script_json.is_file()
    assert job.video_silent.is_file()


def test_run_voice_early_check_failure_returns_nonzero(tmp_path: Path) -> None:
    """An early-check failure stops before any resume/job work, non-zero."""
    config = _config(tmp_path)
    out = io.StringIO()

    def _spy_voiceover(script, output_dir, provider, config):
        raise AssertionError("voiceover must not run when early checks fail")

    rc = main.run_voice(
        "20250101T000000Z-tcp",
        config,
        tts_provider=object(),
        voiceover_fn=_spy_voiceover,
        early_checks_fn=_bad_early_checks,
        out=out,
    )

    assert rc == 2
    assert "pre-flight check failed" in out.getvalue()


# --------------------------------------------------------------------------- #
# run_assemble (Req 8, 9, 10.5, 10.6): resume -> mux silent video + voiceover
# --------------------------------------------------------------------------- #


def _final_ok() -> main.FinalValidation:
    return main.FinalValidation(
        success=True, has_video_stream=True, has_audio_stream=True, detail=None
    )


def _ffmpeg_ok(_timeout_s: int) -> bool:
    return True


def _write_media(job: main.JobPaths) -> None:
    """Write present, non-empty silent video + voiceover for the upstream check."""
    job.root.mkdir(parents=True, exist_ok=True)
    job.video_silent.write_bytes(b"video-bytes")
    job.voiceover_wav.write_bytes(b"RIFFaudio")


def test_run_assemble_reuses_media_and_assembles(
    tmp_path: Path, media_validity_by_existence
) -> None:
    """Valid silent video + voiceover -> assemble + validate, rc 0."""
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    _write_media(job)

    assemble_calls: list[float] = []

    def _fake_assemble(job_arg, sync_tolerance_s):
        assemble_calls.append(sync_tolerance_s)
        job_arg.final_mp4.write_bytes(b"final-mp4-bytes")
        return main.AssemblyResult(success=True, output_path=job_arg.final_mp4, detail=None)

    rc = main.run_assemble(
        job_id,
        config,
        ffmpeg_check=_ffmpeg_ok,
        assemble_fn=_fake_assemble,
        validate_final_fn=lambda path: _final_ok(),
        out=out,
    )

    assert rc == 0
    assert assemble_calls == [config.sync_tolerance_s]
    assert job.final_mp4.is_file()
    text = out.getvalue()
    assert "reusing valid media artifacts" in text
    assert "video_silent" in text and "voiceover_wav" in text


def test_run_assemble_missing_voiceover_stops_naming_artifact(
    tmp_path: Path, media_validity_by_existence
) -> None:
    """A missing voiceover stops naming it, non-zero, preserves existing."""
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    job.root.mkdir(parents=True, exist_ok=True)
    job.video_silent.write_bytes(b"video-bytes")
    # voiceover.wav intentionally absent -> upstream check must stop on it.

    def _spy_assemble(job_arg, sync_tolerance_s):
        raise AssertionError("assemble must not run on missing upstream")

    rc = main.run_assemble(
        job_id,
        config,
        ffmpeg_check=_ffmpeg_ok,
        assemble_fn=_spy_assemble,
        validate_final_fn=lambda path: _final_ok(),
        out=out,
    )

    assert rc == 1
    text = out.getvalue()
    assert "voiceover_wav" in text
    assert "missing" in text
    assert not job.final_mp4.is_file()


def test_run_assemble_assembly_failure_returns_nonzero(
    tmp_path: Path, media_validity_by_existence
) -> None:
    """An assembly failure (e.g. duration mismatch) stops non-zero, preserves inputs."""
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    _write_media(job)

    def _fail_assemble(job_arg, sync_tolerance_s):
        return main.AssemblyResult(
            success=False, output_path=None, detail="Duration mismatch; not assembled."
        )

    rc = main.run_assemble(
        job_id,
        config,
        ffmpeg_check=_ffmpeg_ok,
        assemble_fn=_fail_assemble,
        validate_final_fn=lambda path: _final_ok(),
        out=out,
    )

    assert rc == 1
    assert "assembly failed" in out.getvalue()
    # Inputs preserved; no final.mp4 written.
    assert job.video_silent.is_file() and job.voiceover_wav.is_file()
    assert not job.final_mp4.is_file()


def test_run_assemble_validation_failure_returns_nonzero(
    tmp_path: Path, media_validity_by_existence
) -> None:
    """A final-validation failure after a successful mux stops non-zero."""
    config = _config(tmp_path)
    out = io.StringIO()
    job_id = "20250101T000000Z-tcp"
    job = main.resolve_job_paths(job_id, config.output_dir)
    _write_media(job)

    def _fake_assemble(job_arg, sync_tolerance_s):
        job_arg.final_mp4.write_bytes(b"final-mp4-bytes")
        return main.AssemblyResult(success=True, output_path=job_arg.final_mp4, detail=None)

    def _bad_validate(path):
        return main.FinalValidation(
            success=False, has_video_stream=True, has_audio_stream=False,
            detail="has audio stream: FAIL",
        )

    rc = main.run_assemble(
        job_id,
        config,
        ffmpeg_check=_ffmpeg_ok,
        assemble_fn=_fake_assemble,
        validate_final_fn=_bad_validate,
        out=out,
    )

    assert rc == 1
    assert "final validation failed" in out.getvalue()


def test_run_assemble_ffmpeg_precondition_failure_returns_two(tmp_path: Path) -> None:
    """A missing FFmpeg toolchain stops before any job work with rc 2."""
    config = _config(tmp_path)
    out = io.StringIO()

    def _spy_assemble(job_arg, sync_tolerance_s):
        raise AssertionError("assemble must not run when ffmpeg is unavailable")

    rc = main.run_assemble(
        "20250101T000000Z-tcp",
        config,
        ffmpeg_check=lambda _t: False,
        assemble_fn=_spy_assemble,
        validate_final_fn=lambda path: _final_ok(),
        out=out,
    )

    assert rc == 2
    assert "pre-flight check failed (ffmpeg)" in out.getvalue()
