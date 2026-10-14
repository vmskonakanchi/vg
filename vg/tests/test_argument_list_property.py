"""Property test for the subprocess argument-list invariant.

Feature: engineering-video-generator, Property 20
Property 20: Subprocess invocations always use argument lists, never a shell string.
Validates: Requirements 7.6

Req 7.6 (Requirement 7, acceptance criterion 6): when invoking external tools or
executing generated code, the CLI uses subprocess calls with ARGUMENT LISTS and
NEVER passes untrusted code through a shell command string. Every subprocess
entrypoint the render/assembly pipeline touches must therefore:

  * receive its command as a ``list[str]`` (an argv vector) rather than a single
    shell string, and
  * never be invoked with ``shell=True``.

This property exercises that invariant end-to-end across the real invocation
sites, over randomized inputs, by monkeypatching the subprocess entrypoints on
the relevant modules with fakes that RECORD the command passed and its kwargs,
then driving each pipeline call and asserting the recorded command is an argv
list of strings with ``shell`` never True:

  * ``vg.main.assemble`` -> ffmpeg via ``vg.main.subprocess.run`` (durations are
    patched within tolerance so ffmpeg is actually invoked).
  * ``vg.render_video.build_render_command`` -> the pure manim render argv list.
  * ``vg.render_video.run_render_sandbox`` -> ``vg.render_video.subprocess.Popen``
    via ``_default_sandbox_runner`` (started in its own session, no shell).
  * ``vg.main.probe_duration`` / ``vg.main._probe_stream_types`` (final
    validation) / ``vg.main.check_ffmpeg_available`` -> ffprobe/ffmpeg via
    ``vg.main.subprocess.run`` (``shutil.which`` is patched so the probes run).

Fresh temp dirs and fully faked probes/subprocess seams guarantee nothing real
is ever spawned.
"""
from __future__ import annotations

from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import vg.main as main_mod
import vg.render_video as render_mod
from vg.main import (
    assemble,
    check_ffmpeg_available,
    probe_duration,
    validate_final,
)
from vg.models import JobPaths
from vg.render_video import build_render_command, run_render_sandbox

# --------------------------------------------------------------------------- #
# The invariant under test
# --------------------------------------------------------------------------- #


def _assert_argument_list(command: object, kwargs: dict) -> None:
    """Assert ``command`` is an argv ``list[str]`` and ``shell`` is never True.

    This is the single core assertion Property 20 makes of EVERY recorded
    subprocess invocation (Req 7.6): the command must be a list, every element
    must be a string, and no invocation may opt into shell interpretation.
    """
    assert isinstance(command, list), (
        f"subprocess command must be an argument list, got {type(command).__name__}"
    )
    assert all(isinstance(part, str) for part in command), (
        "every element of the subprocess argument list must be a string"
    )
    assert kwargs.get("shell") is not True, "subprocess must never be invoked with shell=True"


# --------------------------------------------------------------------------- #
# Fakes that record the command + kwargs and return a successful-looking result
# --------------------------------------------------------------------------- #


class _FakeCompleted:
    """Minimal stand-in for ``subprocess.CompletedProcess`` with canned output."""

    def __init__(self, stdout: str = "", returncode: int = 0) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


class _FakePopen:
    """Minimal stand-in for ``subprocess.Popen`` used by the sandbox runner.

    Records nothing itself; the recording wrapper captures the command/kwargs
    before constructing this. ``communicate`` returns a clean, successful run so
    ``_default_sandbox_runner`` takes its non-timeout path without spawning
    anything real.
    """

    def __init__(self) -> None:
        self.returncode = 0

    def communicate(self, timeout: float | None = None) -> tuple[str, str]:
        return ("", "")


# --------------------------------------------------------------------------- #
# Generators — randomized render/assembly invocation inputs
# --------------------------------------------------------------------------- #

# Filesystem-ish path segments: non-empty, no separators / NUL, so the generated
# job paths and animation paths are well-formed argv tokens.
_PATH_SEGMENT = st.text(
    alphabet=st.characters(
        min_codepoint=33,
        max_codepoint=126,
        blacklist_characters="/\\\x00",
    ),
    min_size=1,
    max_size=20,
)

# Manim Scene class names: identifier-like tokens.
_SCENE_NAME = st.text(
    alphabet=st.characters(min_codepoint=65, max_codepoint=122),
    min_size=1,
    max_size=24,
)

# Quality flags passed to the render command (always a single fixed token).
_QUALITY_FLAG = st.sampled_from(["-ql", "-qm", "-qh", "-qk"])

# Non-negative durations and a positive tolerance; we clamp the pair so the
# narration/video durations always land WITHIN tolerance, which is what forces
# ``assemble`` down its ffmpeg-invoking path.
_DURATION = st.floats(min_value=0.0, max_value=600.0, allow_nan=False, allow_infinity=False)
_TOLERANCE = st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False)


def _make_job(tmp_root: Path, job_segment: str) -> JobPaths:
    """Build a JobPaths rooted at a fresh unique directory under ``tmp_root``."""
    root = tmp_root / job_segment
    return JobPaths(
        root=root,
        research_md=root / "research.md",
        sources_json=root / "sources.json",
        script_json=root / "script.json",
        animation_py=root / "animation.py",
        video_silent=root / "video_silent.mp4",
        render_report=root / "render_report.json",
        voiceover_wav=root / "voiceover.wav",
        voice_report=root / "voice_report.json",
        final_mp4=root / "final.mp4",
    )


# --------------------------------------------------------------------------- #
# Property 20
# --------------------------------------------------------------------------- #


@settings(max_examples=200, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    job_segment=_PATH_SEGMENT,
    anim_segment=_PATH_SEGMENT,
    scene_name=_SCENE_NAME,
    quality=_QUALITY_FLAG,
    base_duration=_DURATION,
    tolerance=_TOLERANCE,
    offset=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
def test_pipeline_subprocess_invocations_use_argument_lists(
    tmp_path_factory,
    job_segment: str,
    anim_segment: str,
    scene_name: str,
    quality: str,
    base_duration: float,
    tolerance: float,
    offset: float,
    monkeypatch,
) -> None:
    """Feature: engineering-video-generator, Property 20.

    Over randomized job paths, scene names, quality flags, durations, and
    tolerances, EVERY subprocess invocation the render/assembly pipeline makes
    is an argv ``list[str]`` and never uses ``shell=True`` (Req 7.6).
    """
    tmp_root = tmp_path_factory.mktemp("prop20")
    job = _make_job(tmp_root, job_segment)
    anim_path = tmp_root / anim_segment / "animation.py"

    recorded: list[tuple[object, dict]] = []

    def _record_run(args, **kwargs):
        recorded.append((args, kwargs))
        # ffprobe duration/stream calls read JSON stdout; a decoding, video+audio
        # payload keeps probe_duration/validate_final on their "measured" paths.
        return _FakeCompleted(
            stdout=(
                '{"format": {"duration": "' + f"{base_duration:.3f}" + '"}, '
                '"streams": [{"codec_type": "video"}, {"codec_type": "audio"}]}'
            ),
            returncode=0,
        )

    def _record_popen(args, **kwargs):
        recorded.append((args, kwargs))
        # The sandbox runner expects a Popen it can communicate() with; it must
        # NOT have been handed shell=True (asserted below) and must lead its own
        # session (asserted below via kwargs).
        return _FakePopen()

    # Patch the subprocess seams on both modules and make the FFmpeg toolchain
    # "resolve" so the probes actually run instead of short-circuiting.
    monkeypatch.setattr(main_mod.subprocess, "run", _record_run)
    monkeypatch.setattr(main_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(render_mod.subprocess, "Popen", _record_popen)

    # --- Site A: build_render_command is a pure argv builder (Req 7.6) ---
    command = build_render_command(anim_path, scene_name, quality=quality)
    _assert_argument_list(command, {})
    # It is specifically the manim render argv, with the untrusted file passed as
    # a single path token and the quality flag as a fixed token.
    assert command[1:4] == ["-m", "manim", "render"]
    assert quality in command
    assert str(anim_path) in command
    assert scene_name in command

    # --- Site B: run_render_sandbox -> Popen via _default_sandbox_runner ---
    before_popen = len(recorded)
    result = run_render_sandbox(
        anim_path, job.root, scene_name, timeout_s=5, quality=quality
    )
    assert result.timed_out is False
    assert len(recorded) == before_popen + 1
    popen_cmd, popen_kwargs = recorded[-1]
    _assert_argument_list(popen_cmd, popen_kwargs)
    # The sandbox hardening: own process group, confined cwd, scrubbed env, and
    # emphatically no shell (Req 7.6, 3.7, 3.9).
    assert popen_kwargs.get("start_new_session") is True
    assert popen_kwargs.get("shell") is not True
    assert "env" in popen_kwargs and isinstance(popen_kwargs["env"], dict)

    # --- Site C: probe_duration -> ffprobe via subprocess.run (Req 8.4) ---
    before = len(recorded)
    probe_duration(job.video_silent)
    assert len(recorded) == before + 1
    _assert_argument_list(*recorded[-1])
    assert recorded[-1][0][0] == "ffprobe"

    # --- Site D: assemble -> ffmpeg via subprocess.run, durations in tolerance ---
    # Patch probe_duration so both inputs measure within tolerance, forcing the
    # ffmpeg invocation (otherwise assemble stops before spawning anything).
    video_s = base_duration
    narration_s = base_duration + min(offset, tolerance) * 0.5  # strictly within tolerance

    def _within_tolerance_probe(path, timeout_s: int = 60):
        name = Path(path).name
        if name == "video_silent.mp4":
            return video_s
        if name == "voiceover.wav":
            return narration_s
        return None

    monkeypatch.setattr(main_mod, "probe_duration", _within_tolerance_probe)

    before = len(recorded)
    asm = assemble(job, sync_tolerance_s=tolerance)
    # Within tolerance + ffmpeg "exit 0" -> ffmpeg was invoked exactly once.
    assert asm.success is True
    assert len(recorded) == before + 1
    ffmpeg_cmd, ffmpeg_kwargs = recorded[-1]
    _assert_argument_list(ffmpeg_cmd, ffmpeg_kwargs)
    assert ffmpeg_cmd[0] == "ffmpeg"

    # --- Site E: validate_final -> ffprobe stream enumeration via subprocess.run ---
    # Make final.mp4 a non-empty file so validation reaches the ffprobe stage.
    job.final_mp4.parent.mkdir(parents=True, exist_ok=True)
    job.final_mp4.write_bytes(b"\x00mp4-bytes")
    before = len(recorded)
    final = validate_final(job.final_mp4)
    assert final.success is True  # faked probe reports both a video and audio stream
    assert len(recorded) == before + 1
    _assert_argument_list(*recorded[-1])
    assert recorded[-1][0][0] == "ffprobe"

    # --- Site F: check_ffmpeg_available -> `ffmpeg -version` via subprocess.run ---
    before = len(recorded)
    assert check_ffmpeg_available(timeout_s=5) is True
    assert len(recorded) == before + 1
    ver_cmd, ver_kwargs = recorded[-1]
    _assert_argument_list(ver_cmd, ver_kwargs)
    assert ver_cmd == ["ffmpeg", "-version"]
