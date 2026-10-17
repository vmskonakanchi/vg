"""Unit tests for the duration-sync check and FFmpeg assembly (Req 8.1-8.8).

Covers the three decision paths of ``assemble``:

- within tolerance + FFmpeg exit 0 -> success, ``final.mp4`` path returned, and
  the FFmpeg invocation uses an argument list with explicit stream maps,
  ``-c:v copy`` / ``-c:a aac``, and NO ``-shortest`` (Req 8.1, 8.2, 8.3, 8.5, 8.8).
- outside tolerance -> ``success=False``, mismatch reported, FFmpeg NEVER
  invoked, inputs preserved and no narration truncation (Req 8.6).
- FFmpeg non-zero exit -> ``success=False``, inputs preserved, no success
  reported (Req 8.7).

The duration probe (``vg.main.probe_duration``) and ``subprocess.run`` are
patched on ``vg.main`` so no real ffprobe/ffmpeg process is ever spawned.
"""
from pathlib import Path

from vg.main import assemble, probe_duration
from vg.models import JobPaths


class _Completed:
    """Minimal stand-in for ``subprocess.CompletedProcess``."""

    def __init__(self, returncode: int = 0, stderr: str = ""):
        self.returncode = returncode
        self.stdout = ""
        self.stderr = stderr


def _job(tmp_path: Path) -> JobPaths:
    """Build a JobPaths rooted in a tmp dir with the two assembly inputs present."""
    root = tmp_path / "job"
    root.mkdir()
    video = root / "video_silent.mp4"
    audio = root / "voiceover.wav"
    # Create non-empty input files so "preserved" assertions are meaningful.
    video.write_bytes(b"\x00video")
    audio.write_bytes(b"\x00audio")
    return JobPaths(
        root=root,
        research_md=root / "research.md",
        sources_json=root / "sources.json",
        script_json=root / "script.json",
        animation_py=root / "animation.py",
        video_silent=video,
        render_report=root / "render_report.json",
        voiceover_wav=audio,
        voice_report=root / "voice_report.json",
        final_mp4=root / "final.mp4",
    )


def _patch_durations(monkeypatch, video_s: float, audio_s: float) -> None:
    """Patch probe_duration to return fixed durations by path."""

    def _probe(path, timeout_s: int = 60):
        if Path(path).name == "video_silent.mp4":
            return video_s
        if Path(path).name == "voiceover.wav":
            return audio_s
        return None

    monkeypatch.setattr("vg.main.probe_duration", _probe)


def test_within_tolerance_and_ffmpeg_success(tmp_path, monkeypatch):
    # Narration vs video within 2.0 s and ffmpeg exits 0 -> success (Req 8.5, 8.8).
    job = _job(tmp_path)
    _patch_durations(monkeypatch, video_s=10.0, audio_s=11.0)

    recorded = {}

    def _run(args, **kwargs):
        assert isinstance(args, list), "ffmpeg must be invoked with an argument list"
        recorded["args"] = args
        return _Completed(returncode=0)

    monkeypatch.setattr("vg.main.subprocess.run", _run)

    result = assemble(job, sync_tolerance_s=2.0)

    assert result.success is True
    assert result.output_path == job.final_mp4

    args = recorded["args"]
    # Explicit stream maps and copy/aac codecs are present (Req 8.1, 8.2, 8.3).
    assert "-map" in args
    assert "0:v:0" in args
    assert "1:a:0" in args
    # -map 0:v:0 and -map 1:a:0 are adjacent pairs.
    assert args[args.index("0:v:0") - 1] == "-map"
    assert args[args.index("1:a:0") - 1] == "-map"
    assert args[args.index("copy") - 1] == "-c:v"
    assert args[args.index("aac") - 1] == "-c:a"
    # No silent cut: -shortest must never be used (Req 8.6).
    assert "-shortest" not in args
    # Both inputs and the final.mp4 output are on the command line.
    assert str(job.video_silent) in args
    assert str(job.voiceover_wav) in args
    assert str(job.final_mp4) in args


def test_outside_tolerance_stops_without_invoking_ffmpeg(tmp_path, monkeypatch):
    # Diff exceeds tolerance -> stop, report mismatch, ffmpeg NOT invoked (Req 8.6).
    job = _job(tmp_path)
    _patch_durations(monkeypatch, video_s=10.0, audio_s=20.0)

    def _run_should_not_be_called(args, **kwargs):
        raise AssertionError("ffmpeg must not run when durations exceed tolerance")

    monkeypatch.setattr("vg.main.subprocess.run", _run_should_not_be_called)

    result = assemble(job, sync_tolerance_s=2.0)

    assert result.success is False
    assert result.output_path is None
    assert "mismatch" in (result.detail or "").lower()
    assert "not truncated" in (result.detail or "").lower()
    # Inputs preserved; no final.mp4 produced.
    assert job.video_silent.exists()
    assert job.voiceover_wav.exists()
    assert not job.final_mp4.exists()


def test_ffmpeg_nonzero_exit_stops_and_preserves_inputs(tmp_path, monkeypatch):
    # ffmpeg exits non-zero -> success False, inputs preserved, no success (Req 8.7).
    job = _job(tmp_path)
    _patch_durations(monkeypatch, video_s=10.0, audio_s=10.5)

    def _run(args, **kwargs):
        assert isinstance(args, list), "ffmpeg must be invoked with an argument list"
        return _Completed(returncode=1, stderr="boom")

    monkeypatch.setattr("vg.main.subprocess.run", _run)

    result = assemble(job, sync_tolerance_s=2.0)

    assert result.success is False
    assert result.output_path is None
    assert "exit code 1" in (result.detail or "")
    # Inputs preserved.
    assert job.video_silent.exists()
    assert job.voiceover_wav.exists()


def test_unmeasurable_duration_stops_without_assembly(tmp_path, monkeypatch):
    # A None duration (cannot measure) -> stop without invoking ffmpeg.
    job = _job(tmp_path)

    def _probe(path, timeout_s: int = 60):
        return None if Path(path).name == "voiceover.wav" else 10.0

    monkeypatch.setattr("vg.main.probe_duration", _probe)
    monkeypatch.setattr(
        "vg.main.subprocess.run",
        lambda args, **kwargs: (_ for _ in ()).throw(
            AssertionError("ffmpeg must not run when a duration is unmeasurable")
        ),
    )

    result = assemble(job, sync_tolerance_s=2.0)

    assert result.success is False
    assert result.output_path is None
    assert str(job.voiceover_wav) in (result.detail or "")


def test_probe_duration_uses_argument_list_and_parses_format(tmp_path, monkeypatch):
    # probe_duration invokes ffprobe with an argument list and reads format.duration.
    recorded = {}

    monkeypatch.setattr("vg.main.shutil.which", lambda name: f"/usr/bin/{name}")

    def _run(args, **kwargs):
        assert isinstance(args, list), "ffprobe must be invoked with an argument list"
        recorded["args"] = args

        class _C:
            returncode = 0
            stdout = '{"format": {"duration": "12.5"}}'
            stderr = ""

        return _C()

    monkeypatch.setattr("vg.main.subprocess.run", _run)

    duration = probe_duration(tmp_path / "clip.mp4")

    assert duration == 12.5
    assert recorded["args"][0] == "ffprobe"
    assert "format=duration" in recorded["args"]


def test_probe_duration_none_when_ffprobe_missing(monkeypatch):
    # ffprobe not on PATH -> cannot measure -> None.
    monkeypatch.setattr("vg.main.shutil.which", lambda name: None)
    monkeypatch.setattr(
        "vg.main.subprocess.run",
        lambda args, **kwargs: (_ for _ in ()).throw(
            AssertionError("ffprobe must not run when it is missing from PATH")
        ),
    )

    assert probe_duration(Path("/nope/clip.mp4")) is None


def test_build_atempo_filter() -> None:
    from vg.main import build_atempo_filter
    assert build_atempo_filter(0.8) == "atempo=0.8"
    assert build_atempo_filter(1.5) == "atempo=1.5"
    assert build_atempo_filter(0.4) == "atempo=0.5,atempo=0.8"


def test_assembly_with_audio_speed_applies_atempo_filter(tmp_path, monkeypatch):
    job = _job(tmp_path)
    # 10s audio vs 20s video: diff 10s exceeds 2s tolerance
    _patch_durations(monkeypatch, video_s=20.0, audio_s=10.0)

    recorded = {}

    def _run(args, **kwargs):
        recorded["args"] = args
        return _Completed(returncode=0)

    monkeypatch.setattr("vg.main.subprocess.run", _run)

    # With audio_speed=0.5, effective duration = 10 / 0.5 = 20s. Diff = 0.0s!
    result = assemble(job, sync_tolerance_s=2.0, audio_speed=0.5)

    assert result.success is True
    args = recorded["args"]
    assert "-filter:a" in args
    assert "atempo=0.5" in args


def test_assembly_with_sync_mode_stretch(tmp_path, monkeypatch):
    job = _job(tmp_path)
    # 16s audio vs 20s video: diff 4s exceeds 2s tolerance
    _patch_durations(monkeypatch, video_s=20.0, audio_s=16.0)

    recorded = {}

    def _run(args, **kwargs):
        recorded["args"] = args
        return _Completed(returncode=0)

    monkeypatch.setattr("vg.main.subprocess.run", _run)

    # sync_mode="stretch" automatically calculates speed = 16 / 20 = 0.8
    result = assemble(job, sync_tolerance_s=2.0, sync_mode="stretch")

    assert result.success is True
    args = recorded["args"]
    assert "-filter:a" in args
    assert "atempo=0.8" in args


def test_assembly_with_sync_mode_pad(tmp_path, monkeypatch):
    job = _job(tmp_path)
    # 15s audio vs 20s video: diff 5s exceeds 2s tolerance
    _patch_durations(monkeypatch, video_s=20.0, audio_s=15.0)

    recorded = {}

    def _run(args, **kwargs):
        recorded["args"] = args
        return _Completed(returncode=0)

    monkeypatch.setattr("vg.main.subprocess.run", _run)

    # sync_mode="pad" pads trailing silence with apad
    result = assemble(job, sync_tolerance_s=2.0, sync_mode="pad")

    assert result.success is True
    args = recorded["args"]
    assert "-filter:a" in args
    assert "apad" in args
