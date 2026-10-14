"""Property test for the duration-sync assembly decision.

Feature: engineering-video-generator, Property 13
Property 13: Duration-sync decision matches the tolerance.
Validates: Requirements 8.5, 8.6

``assemble(job, sync_tolerance_s)`` measures the narration (``voiceover.wav``)
and video (``video_silent.mp4``) durations via :func:`vg.main.probe_duration`
and decides whether to run FFmpeg based purely on the duration difference:

- WHEN ``|narration - video| <= sync_tolerance_s`` -> proceed to FFmpeg
  assembly (Req 8.5).
- IF ``|narration - video| > sync_tolerance_s`` -> STOP, return
  ``success=False`` reporting a mismatch, with FFmpeg NEVER invoked and the
  narration NOT truncated (Req 8.6).

The property exercised here is the biconditional:

    FFmpeg assembly is attempted  IFF  |narration - video| <= sync_tolerance_s

The implementation stops with ``diff > sync_tolerance_s``, so a difference
exactly equal to the tolerance PROCEEDS. These tests compute the expected
outcome from the SAME generated floats (``abs(n - v) <= tol``) so the
biconditional holds without float-precision flakiness, and they deliberately
include near-boundary and exactly-on-boundary values.

Both external seams are patched on ``vg.main``: ``probe_duration`` returns the
generated durations by filename and ``subprocess.run`` is a fake that records
whether it was called -- no real ffprobe/ffmpeg process is ever spawned
(Req 13.4).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from vg.main import assemble
from vg.models import JobPaths


class _Completed:
    """Minimal stand-in for ``subprocess.CompletedProcess`` (ffmpeg exit 0)."""

    def __init__(self, returncode: int = 0, stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = ""
        self.stderr = stderr


def _job(root: Path) -> JobPaths:
    """Build a JobPaths under ``root`` with non-empty assembly input files."""
    root.mkdir(parents=True, exist_ok=True)
    video = root / "video_silent.mp4"
    audio = root / "voiceover.wav"
    # Non-empty placeholders so "inputs preserved / not truncated" assertions
    # are meaningful (a truncation would change size or remove the file).
    video.write_bytes(b"\x00video-bytes")
    audio.write_bytes(b"\x00audio-bytes")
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


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #
# Positive, finite media durations in a realistic range.
_DURATION = st.floats(
    min_value=0.1,
    max_value=600.0,
    allow_nan=False,
    allow_infinity=False,
)

# Sync tolerances span 0.0 (strictest), the 2.0 default, and larger budgets.
_TOLERANCE = st.one_of(
    st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    st.sampled_from([0.0, 2.0, 1.999, 2.001]),
)


@settings(max_examples=200)
@given(
    video_duration=_DURATION,
    narration_duration=_DURATION,
    sync_tolerance_s=_TOLERANCE,
)
def test_duration_sync_decision_matches_tolerance(
    video_duration: float,
    narration_duration: float,
    sync_tolerance_s: float,
) -> None:
    """Feature: engineering-video-generator, Property 13.

    FFmpeg assembly is attempted IFF the absolute duration difference is within
    the sync tolerance (Req 8.5, 8.6). When within tolerance the result is a
    success; when outside, assembly is NOT attempted, the result reports a
    mismatch and that the narration was not truncated, and the input files are
    left intact.
    """
    # Expected outcome computed from the SAME floats the implementation sees,
    # mirroring its exact `diff > tol` stop rule (so `<=` -> proceed, including
    # the exactly-on-boundary case). This keeps the biconditional precise.
    expected_within_tolerance = (
        abs(narration_duration - video_duration) <= sync_tolerance_s
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        job = _job(Path(tmp_dir) / "job")

        # Record the pre-assembly state of the inputs so we can prove the
        # narration (and video) are not truncated/removed on the stop path.
        video_bytes_before = job.video_silent.read_bytes()
        audio_bytes_before = job.voiceover_wav.read_bytes()

        def _probe(path, timeout_s: int = 60):
            name = Path(path).name
            if name == "video_silent.mp4":
                return video_duration
            if name == "voiceover.wav":
                return narration_duration
            return None

        ffmpeg_called = {"value": False}

        def _run(args, **kwargs):
            # ffmpeg must always be invoked with an argument list, never a shell
            # string (Req 8.1); record that assembly was attempted.
            assert isinstance(args, list)
            ffmpeg_called["value"] = True
            return _Completed(returncode=0)

        # Patch both external seams on vg.main (the Hypothesis `monkeypatch`
        # fixture is unreliable with @given, so patch/restore by hand).
        import vg.main as main

        original_probe = main.probe_duration
        original_run = main.subprocess.run
        main.probe_duration = _probe  # type: ignore[assignment]
        main.subprocess.run = _run  # type: ignore[assignment]
        try:
            result = assemble(job, sync_tolerance_s=sync_tolerance_s)
        finally:
            main.subprocess.run = original_run
            main.probe_duration = original_probe

        # Biconditional: assembly attempted IFF within tolerance (Req 8.5, 8.6).
        assert ffmpeg_called["value"] is expected_within_tolerance

        if expected_within_tolerance:
            # Within tolerance -> proceeded and ffmpeg exited 0 -> success.
            assert result.success is True
            assert result.output_path == job.final_mp4
        else:
            # Outside tolerance -> stop, no ffmpeg, no success (Req 8.6).
            assert result.success is False
            assert result.output_path is None
            detail = (result.detail or "").lower()
            assert "mismatch" in detail
            assert "not truncated" in detail
            # Inputs untouched: still present and byte-for-byte identical, so
            # the narration was neither truncated nor removed (Req 8.6).
            assert job.video_silent.exists()
            assert job.voiceover_wav.exists()
            assert job.video_silent.read_bytes() == video_bytes_before
            assert job.voiceover_wav.read_bytes() == audio_bytes_before
            # No final.mp4 produced on the stop path.
            assert not job.final_mp4.exists()
