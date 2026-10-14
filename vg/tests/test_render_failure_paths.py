"""Unit tests for the Render_Module failure paths (task 7.11).

Tag: Feature: engineering-video-generator, Task 7.11
Validates: Requirements 13.1, 13.2, 13.4

These are deterministic, example-based unit tests (Req 13.1) that drive the
`test_and_render` repair loop through each discrete render failure path WITHOUT
spawning a real Manim process, ffprobe, or network client (Req 13.4). Every
external edge is injected as a FAKE through the loop's seams:

- the sandbox runner (`sandbox_runner`) returns a canned `SandboxResult`
  (standing in for a patched `subprocess.run` / `TimeoutExpired`),
- the ffprobe probe (`probe`) returns a canned `MediaProbe` (standing in for a
  patched ffprobe fixture),
- the repair seam (`repair`) rewrites `animation.py` with canned source.

Each failure path asserts BOTH an observable error indication on the returned
`RenderResult` (success False + the right `failed_phase` + a non-empty
`error_detail`, Req 13.1) AND that `render_report.json` is written and preserved
under the output dir recording the failure (Req 13.2). This file is additive and
does NOT touch `test_test_and_render.py`.

Failure paths covered:
1. Invalid generated Python (static-check fail) -> failed_phase "static".
2. Render subprocess failure, non-zero exit -> failed_phase "render".
3. Render subprocess timeout (TimeoutExpired) -> failed_phase "timeout".
4. Missing video output (sandbox exit 0, no file) -> failed_phase "validation".
5. Corrupt / non-decoding output (probe ok=False) -> failed_phase "validation".
6. Corrupt output via dimension mismatch -> failed_phase "validation".
"""
from __future__ import annotations

from pathlib import Path

from vg.models import RenderReport
from vg.render_video import (
    MAX_ATTEMPTS,
    MediaProbe,
    RENDER_REPORT_NAME,
    SandboxResult,
    VIDEO_SILENT_NAME,
    test_and_render,
)

# A valid, parseable scene referencing only real manim symbols. Written so the
# real static_checks (ast.parse/py_compile + symbol check) pass and the scene
# name is parseable; the sandbox/ffprobe are faked so Manim never runs on it.
_GOOD_SOURCE = (
    "from manim import Scene, Text\n\n\n"
    "class Explainer(Scene):\n"
    "    def construct(self):\n"
    "        self.add(Text('TCP'))\n"
)

# Deliberately broken source: a syntax error fails static_checks' parse stage,
# so repair that keeps returning this never clears the static failure.
_BROKEN_SOURCE = "from manim import Scene\n\nclass Explainer(Scene:\n    pass\n"


class _FakeConfig:
    """Minimal Config stand-in; only render dimensions/fps are read by the loop."""

    render_width = 1920
    render_height = 1080
    render_fps = 30.0
    api_timeout_s = 60


def _write(path: Path, source: str) -> Path:
    path.write_text(source, encoding="utf-8")
    return path


def _passing_probe(video_path: Path) -> MediaProbe:
    """ffprobe fake whose metadata matches _FakeConfig/expected (all checks pass)."""
    return MediaProbe(ok=True, width=1920, height=1080, fps=30.0, duration_s=1.0)


def _read_report(output_dir: Path) -> RenderReport:
    """Load the persisted render_report.json, asserting it exists (Req 13.2)."""
    report_path = output_dir / RENDER_REPORT_NAME
    assert report_path.is_file(), "render_report.json must be written/preserved"
    return RenderReport.model_validate_json(report_path.read_text())


def _never_called_sandbox(command, cwd, env, timeout_s):  # pragma: no cover
    raise AssertionError("sandbox must not run on this path")


# --------------------------------------------------------------------------- #
# 1. Invalid generated Python: static-check fail (Req 13.1, 13.2)
# --------------------------------------------------------------------------- #
def test_invalid_python_static_check_fails(tmp_path: Path) -> None:
    """A file with a syntax error, repaired only to more broken code, exhausts
    attempts in the static phase; the sandbox is never reached and the failure
    report is preserved."""
    animation = _write(tmp_path / "animation.py", _BROKEN_SOURCE)

    repair_calls: list[str] = []

    def repair(detail, source):
        repair_calls.append(detail)
        return _BROKEN_SOURCE  # keeps producing invalid code

    result = test_and_render(
        animation,
        tmp_path,
        _FakeConfig(),
        repair=repair,
        sandbox_runner=_never_called_sandbox,
        probe=_passing_probe,
    )

    # Observable error indication (Req 13.1).
    assert result.success is False
    assert result.failed_phase == "static"
    assert result.error_detail
    assert result.output_path is None
    assert result.attempts == MAX_ATTEMPTS == 3
    assert len(repair_calls) == 2  # two repairs between the three attempts

    # render_report.json written and preserved recording the failure (Req 13.2).
    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failed_phase == "static"
    assert report.attempts == 3


# --------------------------------------------------------------------------- #
# 2. Render subprocess failure: non-zero exit (Req 13.1, 13.2)
# --------------------------------------------------------------------------- #
def test_render_subprocess_nonzero_exit(tmp_path: Path) -> None:
    """Static passes but the sandbox keeps exiting non-zero (no video written);
    repair keeps the file valid so every attempt reaches the sandbox, and the
    run exhausts in the render phase with the report preserved."""
    animation = _write(tmp_path / "animation.py", _GOOD_SOURCE)

    sandbox_calls = {"n": 0}

    def failing_sandbox(command, cwd, env, timeout_s) -> SandboxResult:
        # A patched subprocess.run equivalent returning a non-zero exit and
        # writing no video_silent.mp4 (Req 13.4).
        sandbox_calls["n"] += 1
        return SandboxResult(
            returncode=1,
            stdout="",
            stderr="manim: error: scene failed to render",
            timed_out=False,
        )

    def repair(detail, source):
        return _GOOD_SOURCE  # stays valid so static keeps passing

    result = test_and_render(
        animation,
        tmp_path,
        _FakeConfig(),
        repair=repair,
        sandbox_runner=failing_sandbox,
        probe=_passing_probe,
    )

    assert result.success is False
    assert result.failed_phase == "render"
    assert result.error_detail
    assert "exited 1" in result.error_detail
    assert result.output_path is None
    assert result.attempts == 3
    assert sandbox_calls["n"] == 3  # the sandbox was reached each attempt

    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failed_phase == "render"
    assert report.attempts == 3


# --------------------------------------------------------------------------- #
# 3. Render subprocess timeout: TimeoutExpired (Req 13.1, 13.2)
# --------------------------------------------------------------------------- #
def test_render_subprocess_timeout(tmp_path: Path) -> None:
    """The sandbox reports a wall-clock timeout (the real runner raises
    TimeoutExpired and returns timed_out=True); the loop records the timeout
    phase and preserves the failure report."""
    animation = _write(tmp_path / "animation.py", _GOOD_SOURCE)

    def timing_out_sandbox(command, cwd, env, timeout_s) -> SandboxResult:
        # Mirrors _default_sandbox_runner's handling of subprocess.TimeoutExpired:
        # the process group is killed and the result is flagged timed_out.
        return SandboxResult(
            returncode=None,
            stdout="",
            stderr="killed after timeout",
            timed_out=True,
        )

    def repair(detail, source):
        return _GOOD_SOURCE  # keep static passing so the sandbox is reached again

    result = test_and_render(
        animation,
        tmp_path,
        _FakeConfig(),
        repair=repair,
        sandbox_runner=timing_out_sandbox,
        probe=_passing_probe,
    )

    assert result.success is False
    assert result.failed_phase == "timeout"
    assert result.error_detail
    assert "budget" in result.error_detail
    assert result.output_path is None
    assert result.attempts == 3

    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failed_phase == "timeout"
    assert report.attempts == 3


# --------------------------------------------------------------------------- #
# 4. Missing video output (Req 13.1, 13.2)
# --------------------------------------------------------------------------- #
def test_missing_video_output_fails_validation(tmp_path: Path) -> None:
    """Static + sandbox succeed (exit 0) but no video_silent.mp4 is produced;
    the 'exists' media check fails, so the run exhausts in the validation phase
    with the report preserved."""
    animation = _write(tmp_path / "animation.py", _GOOD_SOURCE)

    def exit_zero_no_video(command, cwd, env, timeout_s) -> SandboxResult:
        # Clean exit but deliberately writes NO video file (missing output).
        return SandboxResult(returncode=0, stdout="ok", stderr="", timed_out=False)

    probe_calls = {"n": 0}

    def never_decodes(video_path: Path) -> MediaProbe:  # pragma: no cover
        # Should never be invoked: validate_silent_video short-circuits on the
        # missing file before probing. Guards against an accidental probe call.
        probe_calls["n"] += 1
        raise AssertionError("probe must not run when the output file is missing")

    def repair(detail, source):
        return _GOOD_SOURCE

    result = test_and_render(
        animation,
        tmp_path,
        _FakeConfig(),
        repair=repair,
        sandbox_runner=exit_zero_no_video,
        probe=never_decodes,
    )

    assert result.success is False
    assert result.failed_phase == "validation"
    assert result.error_detail
    assert result.output_path is None
    assert result.attempts == 3
    assert probe_calls["n"] == 0  # the missing file short-circuits before probing

    # The 'exists' check is recorded as failed in the preserved report.
    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failed_phase == "validation"
    exists_check = next(c for c in report.checks if c.name == "exists")
    assert exists_check.passed is False


# --------------------------------------------------------------------------- #
# 5. Corrupt / non-decoding output: probe ok=False (Req 13.1, 13.2)
# --------------------------------------------------------------------------- #
def test_corrupt_non_decoding_output_fails_validation(tmp_path: Path) -> None:
    """The sandbox writes a file but ffprobe cannot decode it (probe ok=False);
    the 'decodes' check fails, exhausting in the validation phase with the
    report preserved."""
    animation = _write(tmp_path / "animation.py", _GOOD_SOURCE)

    def writes_corrupt_file(command, cwd, env, timeout_s) -> SandboxResult:
        # Exit 0 and a file on disk, but the bytes are not a decodable video.
        (Path(cwd) / VIDEO_SILENT_NAME).write_bytes(b"not-a-real-mp4")
        return SandboxResult(returncode=0, stdout="ok", stderr="", timed_out=False)

    def non_decoding_probe(video_path: Path) -> MediaProbe:
        # Patched ffprobe fixture: the file exists but does not decode as video.
        return MediaProbe(ok=False, detail="moov atom not found")

    def repair(detail, source):
        return _GOOD_SOURCE

    result = test_and_render(
        animation,
        tmp_path,
        _FakeConfig(),
        repair=repair,
        sandbox_runner=writes_corrupt_file,
        probe=non_decoding_probe,
    )

    assert result.success is False
    assert result.failed_phase == "validation"
    assert result.error_detail
    assert result.output_path is None
    assert result.attempts == 3

    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failed_phase == "validation"
    # 'exists' passed (file present) but 'decodes' failed (corrupt bytes).
    exists_check = next(c for c in report.checks if c.name == "exists")
    decodes_check = next(c for c in report.checks if c.name == "decodes")
    assert exists_check.passed is True
    assert decodes_check.passed is False


# --------------------------------------------------------------------------- #
# 6. Corrupt output via dimension mismatch (Req 13.1, 13.2)
# --------------------------------------------------------------------------- #
def test_dimension_mismatch_output_fails_validation(tmp_path: Path) -> None:
    """The sandbox writes a decodable file whose resolution does not match the
    configured target; the 'resolution' check fails, exhausting in the
    validation phase with the report preserved."""
    animation = _write(tmp_path / "animation.py", _GOOD_SOURCE)

    def writes_wrong_size_file(command, cwd, env, timeout_s) -> SandboxResult:
        (Path(cwd) / VIDEO_SILENT_NAME).write_bytes(b"\x00fake-mp4")
        return SandboxResult(returncode=0, stdout="ok", stderr="", timed_out=False)

    def wrong_resolution_probe(video_path: Path) -> MediaProbe:
        # Decodes fine, but the dimensions differ from the configured 1920x1080.
        return MediaProbe(ok=True, width=640, height=480, fps=30.0, duration_s=1.0)

    def repair(detail, source):
        return _GOOD_SOURCE

    result = test_and_render(
        animation,
        tmp_path,
        _FakeConfig(),
        repair=repair,
        sandbox_runner=writes_wrong_size_file,
        probe=wrong_resolution_probe,
    )

    assert result.success is False
    assert result.failed_phase == "validation"
    assert result.error_detail
    assert "resolution" in result.error_detail
    assert result.output_path is None
    assert result.attempts == 3

    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failed_phase == "validation"
    resolution_check = next(c for c in report.checks if c.name == "resolution")
    assert resolution_check.passed is False
