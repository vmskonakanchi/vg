"""Unit tests for silent-video media validation (Req 3.3, 3.4, 3.8).

Covers every decision path of ``validate_silent_video`` by injecting a FAKE
ffprobe seam (``probe=...``) that returns canned :class:`MediaProbe` metadata,
so no real ffprobe is ever spawned (Req 13.4):

- all five checks pass when the probe reports matching width/height/fps/duration;
- resolution mismatch -> the resolution check fails with measured vs expected;
- fps just outside 0.1 -> fails; within 0.1 -> passes;
- duration just outside 0.5 s -> fails; within 0.5 s -> passes;
- missing file -> the "exists" check fails and the rest are recorded failed;
- ffprobe failure / no video stream -> the "decodes" check fails.

Every assertion also confirms each :class:`RenderCheck` records a non-empty
``expected`` and ``measured`` string (Req 3.8).
"""
from pathlib import Path

from vg.models import RenderCheck
from vg.render_video import (
    CHECK_DECODES,
    CHECK_DURATION,
    CHECK_EXISTS,
    CHECK_FPS,
    CHECK_RESOLUTION,
    MediaProbe,
    _parse_frame_rate,
    build_render_report,
    validate_silent_video,
    write_render_report,
)

# The configured render target the measurements are compared against.
EXPECTED_W = 1920
EXPECTED_H = 1080
EXPECTED_FPS = 30.0
EXPECTED_DURATION = 12.0


def _video_file(tmp_path: Path) -> Path:
    """Create a non-empty video_silent.mp4 placeholder and return its path."""
    path = tmp_path / "video_silent.mp4"
    path.write_bytes(b"\x00" * 32)
    return path


def _by_name(checks: list[RenderCheck]) -> dict[str, RenderCheck]:
    return {check.name: check for check in checks}


def _assert_each_records_values(checks: list[RenderCheck]) -> None:
    """Every check must record a non-empty expected AND measured string (Req 3.8)."""
    for check in checks:
        assert check.expected, f"{check.name} missing expected value"
        assert check.measured, f"{check.name} missing measured value"


def _good_probe(**overrides) -> MediaProbe:
    values = dict(
        ok=True,
        width=EXPECTED_W,
        height=EXPECTED_H,
        fps=EXPECTED_FPS,
        duration_s=EXPECTED_DURATION,
    )
    values.update(overrides)
    return MediaProbe(**values)


def _validate(tmp_path, probe_result: MediaProbe) -> list[RenderCheck]:
    path = _video_file(tmp_path)
    return validate_silent_video(
        path,
        EXPECTED_W,
        EXPECTED_H,
        EXPECTED_FPS,
        EXPECTED_DURATION,
        probe=lambda _p: probe_result,
    )


def test_all_checks_pass_on_matching_metadata(tmp_path):
    # Matching width/height/fps/duration -> all five checks pass.
    checks = _validate(tmp_path, _good_probe())

    assert [c.name for c in checks] == [
        CHECK_EXISTS,
        CHECK_DECODES,
        CHECK_RESOLUTION,
        CHECK_FPS,
        CHECK_DURATION,
    ]
    assert all(c.passed for c in checks)
    _assert_each_records_values(checks)


def test_resolution_mismatch_fails_that_check(tmp_path):
    # Width/height differ -> resolution check fails, others still pass.
    checks = _validate(tmp_path, _good_probe(width=1280, height=720))
    by_name = _by_name(checks)

    assert by_name[CHECK_RESOLUTION].passed is False
    assert by_name[CHECK_RESOLUTION].measured == "1280x720"
    assert by_name[CHECK_RESOLUTION].expected == "1920x1080"
    assert by_name[CHECK_DECODES].passed is True
    assert by_name[CHECK_FPS].passed is True
    assert by_name[CHECK_DURATION].passed is True
    _assert_each_records_values(checks)


def test_resolution_requires_both_dimensions_exact(tmp_path):
    # Only height off by one pixel -> resolution still fails (0 px delta rule).
    checks = _validate(tmp_path, _good_probe(height=1081))
    assert _by_name(checks)[CHECK_RESOLUTION].passed is False


def test_fps_just_outside_tolerance_fails(tmp_path):
    # 30.0 vs 30.2 is 0.2 off -> outside the 0.1 tolerance -> fails.
    checks = _validate(tmp_path, _good_probe(fps=30.2))
    by_name = _by_name(checks)
    assert by_name[CHECK_FPS].passed is False
    assert by_name[CHECK_FPS].measured == "30.2"
    _assert_each_records_values(checks)


def test_fps_within_tolerance_passes(tmp_path):
    # 30.0 vs 30.1 is exactly 0.1 off -> within tolerance -> passes.
    checks = _validate(tmp_path, _good_probe(fps=30.1))
    assert _by_name(checks)[CHECK_FPS].passed is True


def test_duration_just_outside_tolerance_fails(tmp_path):
    # 12.0 vs 12.6 is 0.6 off -> outside the 0.5 s tolerance -> fails.
    checks = _validate(tmp_path, _good_probe(duration_s=12.6))
    by_name = _by_name(checks)
    assert by_name[CHECK_DURATION].passed is False
    assert by_name[CHECK_DURATION].measured == "12.6s"
    _assert_each_records_values(checks)


def test_duration_within_tolerance_passes(tmp_path):
    # 12.0 vs 12.5 is exactly 0.5 s off -> within tolerance -> passes.
    checks = _validate(tmp_path, _good_probe(duration_s=12.5))
    assert _by_name(checks)[CHECK_DURATION].passed is True


def test_missing_file_fails_exists_check(tmp_path):
    # No file on disk -> exists fails; the probe is never consulted and the
    # remaining four checks are recorded as failed with measured vs expected.
    missing = tmp_path / "video_silent.mp4"

    def _should_not_run(_path):  # pragma: no cover - must not be called
        raise AssertionError("probe must not run when the file is missing")

    checks = validate_silent_video(
        missing,
        EXPECTED_W,
        EXPECTED_H,
        EXPECTED_FPS,
        EXPECTED_DURATION,
        probe=_should_not_run,
    )
    by_name = _by_name(checks)

    assert by_name[CHECK_EXISTS].passed is False
    assert by_name[CHECK_EXISTS].measured == "missing"
    # All five checks are present and failing so the report stays complete.
    assert len(checks) == 5
    assert all(not c.passed for c in checks)
    _assert_each_records_values(checks)


def test_ffprobe_failure_fails_decodes_check(tmp_path):
    # ffprobe could not read the file (non-zero exit / timeout) -> decodes fails
    # and resolution/fps/duration are recorded failed with "n/a" measured.
    probe = MediaProbe(ok=False, detail="ffprobe exited 1: moov atom not found")
    checks = _validate(tmp_path, probe)
    by_name = _by_name(checks)

    assert by_name[CHECK_EXISTS].passed is True
    assert by_name[CHECK_DECODES].passed is False
    assert "moov atom" in by_name[CHECK_DECODES].measured
    for name in (CHECK_RESOLUTION, CHECK_FPS, CHECK_DURATION):
        assert by_name[name].passed is False
        assert by_name[name].measured == "n/a (did not decode)"
    _assert_each_records_values(checks)


def test_no_video_stream_fails_decodes_check(tmp_path):
    # A file with no video stream does not decode as video -> decodes fails.
    probe = MediaProbe(ok=False, detail="no video stream found")
    checks = _validate(tmp_path, probe)
    assert _by_name(checks)[CHECK_DECODES].passed is False


def test_parse_frame_rate_handles_rational_and_scalar():
    assert _parse_frame_rate("30/1") == 30.0
    assert _parse_frame_rate("30000/1001") == 30000 / 1001
    assert _parse_frame_rate("24") == 24.0
    assert _parse_frame_rate("0/0") is None   # ffprobe "unknown"
    assert _parse_frame_rate(None) is None
    assert _parse_frame_rate("") is None


def test_build_render_report_success_when_all_pass(tmp_path):
    checks = _validate(tmp_path, _good_probe())
    report = build_render_report(checks, attempts=1)
    assert report.success is True
    assert report.attempts == 1
    assert report.failed_phase is None
    assert len(report.checks) == 5


def test_build_render_report_failure_when_a_check_fails(tmp_path):
    checks = _validate(tmp_path, _good_probe(fps=35.0))
    report = build_render_report(checks, attempts=3, failed_phase="validation", error_detail="fps off")
    assert report.success is False
    assert report.failed_phase == "validation"
    assert report.error_detail == "fps off"


def test_write_render_report_round_trips(tmp_path):
    import json

    checks = _validate(tmp_path, _good_probe())
    report = build_render_report(checks, attempts=1)
    out = write_render_report(report, tmp_path / "render_report.json")

    assert out.is_file()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["success"] is True
    assert len(data["checks"]) == 5
    # measured vs expected survive the round trip (Req 3.8).
    for check in data["checks"]:
        assert check["expected"]
        assert check["measured"]
