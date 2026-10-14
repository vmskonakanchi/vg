"""Unit tests for the `test_and_render` repair loop (task 7.9).

Tag: Feature: engineering-video-generator, Task 7.9
Validates: Requirements 3.5, 3.6

These tests drive the full static-check -> sandbox render -> media-validation
repair loop WITHOUT ever spawning a real Manim process, ffprobe, or network
client (Req 13.4). Every external edge is injected as a FAKE:

- the sandbox runner (`sandbox_runner`) returns a canned `SandboxResult`,
- the ffprobe probe (`probe`) returns a canned `MediaProbe`,
- the repair seam (`repair`) rewrites `animation.py` with canned source.

Covered:
- success on the first attempt -> success True, attempts == 1, output_path set,
  render_report.json written (Req 3.5).
- static-check failure then repair then success -> attempts == 2 (Req 3.5).
- persistent failure -> attempts == 3, success False, failed_phase + error_detail
  recorded, render_report.json preserved (Req 3.6).
- sandbox timeout -> failed_phase "timeout" recorded (Req 3.9).
- media-validation failure drives a repair.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from vg.models import RenderCheck, RenderReport
from vg.render_video import (
    MAX_ATTEMPTS,
    MediaProbe,
    RENDER_REPORT_NAME,
    SandboxResult,
    VIDEO_SILENT_NAME,
    extract_scene_name,
    test_and_render,
)

# A valid, parseable scene file referencing only real manim symbols. Written to
# the output dir so static_checks' real ast.parse/py_compile pass and the scene
# name is parseable; the sandbox/ffprobe are faked so Manim never runs on it.
_GOOD_SOURCE = (
    "from manim import Scene, Text\n\n\n"
    "class Explainer(Scene):\n"
    "    def construct(self):\n"
    "        self.add(Text('TCP'))\n"
)

# Deliberately broken source: a syntax error fails static_checks' parse stage.
_BROKEN_SOURCE = "from manim import Scene\n\nclass Explainer(Scene:\n    pass\n"


class _FakeConfig:
    """Minimal Config stand-in; only the render dimensions/fps are read."""

    render_width = 1920
    render_height = 1080
    render_fps = 30.0
    api_timeout_s = 60


def _write(path: Path, source: str) -> Path:
    path.write_text(source, encoding="utf-8")
    return path


def _passing_probe(video_path: Path) -> MediaProbe:
    """ffprobe fake: all five media checks pass against _FakeConfig/expected."""
    return MediaProbe(ok=True, width=1920, height=1080, fps=30.0, duration_s=1.0)


def _ok_sandbox(command, cwd, env, timeout_s) -> SandboxResult:
    """Sandbox fake: a clean render. Writes the video so `exists` passes too."""
    (Path(cwd) / VIDEO_SILENT_NAME).write_bytes(b"\x00fake-mp4")
    return SandboxResult(returncode=0, stdout="rendered", stderr="", timed_out=False)


# --------------------------------------------------------------------------- #
# extract_scene_name — AST scene discovery
# --------------------------------------------------------------------------- #
def test_extract_scene_name_finds_scene_subclass(tmp_path: Path) -> None:
    """The first `class X(Scene)` name is parsed statically (no import)."""
    animation = _write(tmp_path / "animation.py", _GOOD_SOURCE)
    assert extract_scene_name(animation) == "Explainer"


def test_extract_scene_name_handles_attribute_base(tmp_path: Path) -> None:
    """`class X(manim.ThreeDScene)` is recognised via the attribute base."""
    src = "import manim\n\nclass Demo(manim.ThreeDScene):\n    pass\n"
    animation = _write(tmp_path / "animation.py", src)
    assert extract_scene_name(animation) == "Demo"


# --------------------------------------------------------------------------- #
# success on first attempt (Req 3.5)
# --------------------------------------------------------------------------- #
def test_success_on_first_attempt(tmp_path: Path) -> None:
    """Static ok + sandbox exit 0 + all media checks pass -> success, attempts==1."""
    animation = _write(tmp_path / "animation.py", _GOOD_SOURCE)

    def no_repair(detail, source):  # pragma: no cover - must never be called
        raise AssertionError("repair must not run on a first-attempt success")

    result = test_and_render(
        animation,
        tmp_path,
        _FakeConfig(),
        repair=no_repair,
        sandbox_runner=_ok_sandbox,
        probe=_passing_probe,
    )

    assert result.success is True
    assert result.attempts == 1
    assert result.failed_phase is None
    assert result.error_detail is None
    assert result.output_path == tmp_path / VIDEO_SILENT_NAME
    assert all(c.passed for c in result.checks)

    # render_report.json was written and reflects success.
    report_path = tmp_path / RENDER_REPORT_NAME
    assert report_path.is_file()
    report = RenderReport.model_validate_json(report_path.read_text())
    assert report.success is True
    assert report.attempts == 1


# --------------------------------------------------------------------------- #
# static failure -> repair -> success (Req 3.5)
# --------------------------------------------------------------------------- #
def test_static_failure_then_repair_then_success(tmp_path: Path) -> None:
    """A broken first file is repaired to a good one -> success on attempt 2."""
    animation = _write(tmp_path / "animation.py", _BROKEN_SOURCE)

    repair_calls: list[str] = []

    def repair(detail, source):
        repair_calls.append(detail)
        return _GOOD_SOURCE  # fix the file so attempt 2 passes static checks

    result = test_and_render(
        animation,
        tmp_path,
        _FakeConfig(),
        repair=repair,
        sandbox_runner=_ok_sandbox,
        probe=_passing_probe,
    )

    assert result.success is True
    assert result.attempts == 2
    assert len(repair_calls) == 1  # exactly one repair between the two attempts
    # The repaired source is what landed on disk.
    assert animation.read_text() == _GOOD_SOURCE


# --------------------------------------------------------------------------- #
# persistent failure -> exhaustion (Req 3.6)
# --------------------------------------------------------------------------- #
def test_persistent_failure_exhausts_attempts(tmp_path: Path) -> None:
    """A file that stays broken is retried the max times, then fails cleanly."""
    animation = _write(tmp_path / "animation.py", _BROKEN_SOURCE)

    repair_calls: list[str] = []

    def repair(detail, source):
        repair_calls.append(detail)
        return _BROKEN_SOURCE  # never fixes it

    def unused_sandbox(command, cwd, env, timeout_s):  # pragma: no cover
        raise AssertionError("sandbox must not run while static checks fail")

    result = test_and_render(
        animation,
        tmp_path,
        _FakeConfig(),
        repair=repair,
        sandbox_runner=unused_sandbox,
        probe=_passing_probe,
    )

    assert result.success is False
    assert result.attempts == MAX_ATTEMPTS == 3
    assert result.failed_phase == "static"
    assert result.error_detail  # a non-empty description was recorded
    assert result.output_path is None
    # Two repairs attempted between the three attempts.
    assert len(repair_calls) == 2

    # render_report.json is preserved and records the failure.
    report_path = tmp_path / RENDER_REPORT_NAME
    assert report_path.is_file()
    report = RenderReport.model_validate_json(report_path.read_text())
    assert report.success is False
    assert report.failed_phase == "static"
    assert report.attempts == 3


# --------------------------------------------------------------------------- #
# sandbox timeout (Req 3.9)
# --------------------------------------------------------------------------- #
def test_sandbox_timeout_records_timeout_phase(tmp_path: Path) -> None:
    """A sandbox timeout surfaces as failed_phase 'timeout' on exhaustion."""
    animation = _write(tmp_path / "animation.py", _GOOD_SOURCE)

    def timing_out_sandbox(command, cwd, env, timeout_s) -> SandboxResult:
        return SandboxResult(
            returncode=None, stdout="", stderr="killed after timeout", timed_out=True
        )

    def repair(detail, source):
        # Keep the file valid so static checks keep passing and the loop keeps
        # reaching the (timing-out) sandbox each attempt.
        return _GOOD_SOURCE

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
    assert result.attempts == 3
    assert "budget" in (result.error_detail or "")

    report = RenderReport.model_validate_json((tmp_path / RENDER_REPORT_NAME).read_text())
    assert report.failed_phase == "timeout"


# --------------------------------------------------------------------------- #
# render (non-zero exit) failure drives a repair (Req 3.5)
# --------------------------------------------------------------------------- #
def test_render_nonzero_exit_then_repair_then_success(tmp_path: Path) -> None:
    """A non-zero sandbox exit feeds stderr to repair; next attempt succeeds."""
    animation = _write(tmp_path / "animation.py", _GOOD_SOURCE)

    sandbox_calls = {"n": 0}

    def flaky_sandbox(command, cwd, env, timeout_s) -> SandboxResult:
        sandbox_calls["n"] += 1
        if sandbox_calls["n"] == 1:
            return SandboxResult(
                returncode=1, stdout="", stderr="NameError: Circle not defined", timed_out=False
            )
        (Path(cwd) / VIDEO_SILENT_NAME).write_bytes(b"\x00fake-mp4")
        return SandboxResult(returncode=0, stdout="ok", stderr="", timed_out=False)

    repair_details: list[str] = []

    def repair(detail, source):
        repair_details.append(detail)
        return _GOOD_SOURCE

    result = test_and_render(
        animation,
        tmp_path,
        _FakeConfig(),
        repair=repair,
        sandbox_runner=flaky_sandbox,
        probe=_passing_probe,
    )

    assert result.success is True
    assert result.attempts == 2
    # The captured stderr was handed to the repair seam (Req 3.5).
    assert any("NameError" in d for d in repair_details)


# --------------------------------------------------------------------------- #
# media-validation failure drives a repair (Req 3.5)
# --------------------------------------------------------------------------- #
def test_media_validation_failure_drives_repair(tmp_path: Path) -> None:
    """A failing media check (wrong resolution) triggers repair, then success."""
    animation = _write(tmp_path / "animation.py", _GOOD_SOURCE)

    probe_calls = {"n": 0}

    def flaky_probe(video_path: Path) -> MediaProbe:
        probe_calls["n"] += 1
        if probe_calls["n"] == 1:
            # Wrong resolution: the `resolution` check fails -> validation phase.
            return MediaProbe(ok=True, width=640, height=480, fps=30.0, duration_s=1.0)
        return MediaProbe(ok=True, width=1920, height=1080, fps=30.0, duration_s=1.0)

    repair_details: list[str] = []

    def repair(detail, source):
        repair_details.append(detail)
        return _GOOD_SOURCE

    result = test_and_render(
        animation,
        tmp_path,
        _FakeConfig(),
        repair=repair,
        sandbox_runner=_ok_sandbox,
        probe=flaky_probe,
    )

    assert result.success is True
    assert result.attempts == 2
    # The validation detail (mentioning the failing check) was fed to repair.
    assert any("Media validation failed" in d for d in repair_details)
    assert any("resolution" in d for d in repair_details)
