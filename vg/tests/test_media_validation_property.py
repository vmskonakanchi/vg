"""Property test for silent-video media validation.

Feature: engineering-video-generator, Property 6
Property 6: Media (video) validation matches the tolerance rule and records
every check.
Validates: Requirements 3.4, 3.8

``validate_silent_video`` runs the five media checks of Requirement 3.4 and
returns one :class:`~vg.models.RenderCheck` per check, EACH recording a
measured vs expected value (Req 3.8). The properties exercised here are:

- The returned list ALWAYS contains all five checks (exists, decodes,
  resolution, fps, duration), in order, each with a non-empty ``expected`` and
  ``measured`` string -- regardless of how early validation fails (Req 3.8).
- With a decoding file present, the tolerance rule is a strict biconditional:
    * resolution.passed  iff  width == expected AND height == expected
      (0 px delta, Req 3.4);
    * fps.passed         iff  |measured_fps - expected_fps| <= 0.1 (Req 3.4);
    * duration.passed    iff  |measured_dur - expected_dur| <= 0.5 (Req 3.4);
    * exists.passed is True (file present) and decodes.passed is True
      (probe ok).
- ``build_render_report(checks, attempts).success`` is True iff all five checks
  pass.
- Failure modes stay complete: a missing file fails ``exists`` with all five
  checks present; a non-decoding probe fails ``decodes`` with
  resolution/fps/duration recorded as not-passed with measured vs expected.

The implementation compares against ``tolerance + _TOLERANCE_EPSILON`` so a
measurement exactly on the boundary (where float error can nudge the diff a
hair above the nominal tolerance) still passes. These tests mirror that exact
semantics -- including the epsilon -- so the biconditional holds without
flakiness. The ffprobe seam is injected (``probe=...``); nothing real is
spawned (Req 13.4).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from vg.models import RenderCheck
from vg.render_video import (
    CHECK_DECODES,
    CHECK_DURATION,
    CHECK_EXISTS,
    CHECK_FPS,
    CHECK_RESOLUTION,
    DEFAULT_DURATION_TOLERANCE_S,
    DEFAULT_FPS_TOLERANCE,
    MediaProbe,
    _TOLERANCE_EPSILON,
    build_render_report,
    validate_silent_video,
)

# --------------------------------------------------------------------------- #
# Fixed expected render target the generated measurements are compared against.
# --------------------------------------------------------------------------- #
EXPECTED_W = 1920
EXPECTED_H = 1080
EXPECTED_FPS = 30.0
EXPECTED_DURATION = 12.0

# The five checks that MUST always be present, in order (Req 3.8).
ALL_CHECK_NAMES = [
    CHECK_EXISTS,
    CHECK_DECODES,
    CHECK_RESOLUTION,
    CHECK_FPS,
    CHECK_DURATION,
]


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #
# Dimensions span values on and off the expected target so the resolution
# biconditional sees genuine matches and mismatches.
_DIMENSION = st.integers(min_value=1, max_value=4000)

# fps/duration offsets deliberately cover three regimes:
#   * comfortably inside the tolerance,
#   * comfortably outside the tolerance,
#   * near the boundary (but off it) so float arithmetic is exercised without
#     landing exactly on the nominal tolerance, where mirror-epsilon handling
#     must agree with the implementation.
_FPS_OFFSET = st.one_of(
    st.floats(min_value=-0.09, max_value=0.09),                 # inside
    st.floats(min_value=0.11, max_value=50.0),                  # outside (+)
    st.floats(min_value=-50.0, max_value=-0.11),                # outside (-)
    st.sampled_from([0.1, -0.1, 0.0999, -0.0999, 0.1001, -0.1001]),  # boundary-ish
)
_DURATION_OFFSET = st.one_of(
    st.floats(min_value=-0.49, max_value=0.49),                 # inside
    st.floats(min_value=0.51, max_value=120.0),                 # outside (+)
    st.floats(min_value=-120.0, max_value=-0.51),               # outside (-)
    st.sampled_from([0.5, -0.5, 0.4999, -0.4999, 0.5001, -0.5001]),  # boundary-ish
)


def _by_name(checks: list[RenderCheck]) -> dict[str, RenderCheck]:
    return {check.name: check for check in checks}


def _assert_complete_report(checks: list[RenderCheck]) -> None:
    """All five checks present, in order, each with non-empty values (Req 3.8)."""
    assert [c.name for c in checks] == ALL_CHECK_NAMES
    for check in checks:
        assert check.expected, f"{check.name} missing expected value"
        assert check.measured, f"{check.name} missing measured value"


def _video_file(root: Path) -> Path:
    """Create a non-empty video_silent.mp4 placeholder and return its path."""
    path = root / "video_silent.mp4"
    path.write_bytes(b"\x00" * 32)
    return path


# --------------------------------------------------------------------------- #
# Property 6 - decoding file: tolerance biconditional + completeness
# --------------------------------------------------------------------------- #


@settings(max_examples=200)
@given(
    width=_DIMENSION,
    height=_DIMENSION,
    fps_offset=_FPS_OFFSET,
    duration_offset=_DURATION_OFFSET,
)
def test_media_validation_matches_tolerance_and_records_every_check(
    width: int,
    height: int,
    fps_offset: float,
    duration_offset: float,
) -> None:
    """Feature: engineering-video-generator, Property 6.

    For a present, decoding file the five checks are always recorded and the
    resolution/fps/duration outcomes match the tolerance rule exactly, with
    exists/decodes passing (Req 3.4, 3.8).
    """
    measured_fps = EXPECTED_FPS + fps_offset
    measured_duration = EXPECTED_DURATION + duration_offset

    # Per-example temp dir in the test body so each run has a fresh real file.
    with tempfile.TemporaryDirectory() as tmp_dir:
        video_path = _video_file(Path(tmp_dir))
        fake_probe = MediaProbe(
            ok=True,
            width=width,
            height=height,
            fps=measured_fps,
            duration_s=measured_duration,
        )
        checks = validate_silent_video(
            video_path,
            EXPECTED_W,
            EXPECTED_H,
            EXPECTED_FPS,
            EXPECTED_DURATION,
            probe=lambda _p, _r=fake_probe: _r,
        )

    # Completeness: every check recorded with measured vs expected (Req 3.8).
    _assert_complete_report(checks)
    by_name = _by_name(checks)

    # exists/decodes pass: the file is present and the probe reports ok.
    assert by_name[CHECK_EXISTS].passed is True
    assert by_name[CHECK_DECODES].passed is True

    # Resolution: exact match on BOTH dimensions, 0 px delta (Req 3.4).
    expected_resolution_ok = width == EXPECTED_W and height == EXPECTED_H
    assert by_name[CHECK_RESOLUTION].passed is expected_resolution_ok

    # fps: within tolerance, mirroring the implementation's epsilon (Req 3.4).
    expected_fps_ok = (
        abs(measured_fps - EXPECTED_FPS)
        <= DEFAULT_FPS_TOLERANCE + _TOLERANCE_EPSILON
    )
    assert by_name[CHECK_FPS].passed is expected_fps_ok

    # duration: within tolerance, mirroring the implementation's epsilon.
    expected_duration_ok = (
        abs(measured_duration - EXPECTED_DURATION)
        <= DEFAULT_DURATION_TOLERANCE_S + _TOLERANCE_EPSILON
    )
    assert by_name[CHECK_DURATION].passed is expected_duration_ok

    # Overall report success is the conjunction of all five checks (Req 3.4).
    report = build_render_report(checks, attempts=1)
    assert report.success is (
        expected_resolution_ok and expected_fps_ok and expected_duration_ok
    )
    assert report.success is all(c.passed for c in checks)


# --------------------------------------------------------------------------- #
# Property 6 - failure modes stay complete (Req 3.8)
# --------------------------------------------------------------------------- #


@settings(max_examples=200)
@given(seed=st.integers())
def test_missing_file_fails_exists_and_records_every_check(seed: int) -> None:
    """Feature: engineering-video-generator, Property 6.

    When the output file is absent, ``exists`` fails and all five checks are
    still present with measured vs expected recorded (Req 3.8).
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        missing = Path(tmp_dir) / "video_silent.mp4"  # never created

        def _probe_must_not_run(_path: Path) -> MediaProbe:  # pragma: no cover
            raise AssertionError("probe must not run when the file is missing")

        checks = validate_silent_video(
            missing,
            EXPECTED_W,
            EXPECTED_H,
            EXPECTED_FPS,
            EXPECTED_DURATION,
            probe=_probe_must_not_run,
        )

    _assert_complete_report(checks)
    by_name = _by_name(checks)
    assert by_name[CHECK_EXISTS].passed is False
    # With exists failing, no check can pass -> the report is a failure.
    assert all(not c.passed for c in checks)
    assert build_render_report(checks, attempts=1).success is False


@settings(max_examples=200)
@given(
    detail=st.text(min_size=1, max_size=60),
    # Measurements the probe would have reported are irrelevant when ok=False,
    # but we still vary them to show the decodes failure short-circuits.
    width=_DIMENSION,
    height=_DIMENSION,
)
def test_non_decoding_probe_fails_decodes_and_records_every_check(
    detail: str,
    width: int,
    height: int,
) -> None:
    """Feature: engineering-video-generator, Property 6.

    When the file is present but does not decode (probe ok=False), ``decodes``
    fails and resolution/fps/duration are recorded as not-passed with measured
    vs expected -- the report stays complete (Req 3.8).
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        video_path = _video_file(Path(tmp_dir))
        fake_probe = MediaProbe(ok=False, detail=detail)
        checks = validate_silent_video(
            video_path,
            EXPECTED_W,
            EXPECTED_H,
            EXPECTED_FPS,
            EXPECTED_DURATION,
            probe=lambda _p, _r=fake_probe: _r,
        )

    _assert_complete_report(checks)
    by_name = _by_name(checks)

    assert by_name[CHECK_EXISTS].passed is True
    assert by_name[CHECK_DECODES].passed is False
    for name in (CHECK_RESOLUTION, CHECK_FPS, CHECK_DURATION):
        assert by_name[name].passed is False
        assert by_name[name].measured == "n/a (did not decode)"

    assert build_render_report(checks, attempts=1).success is False
