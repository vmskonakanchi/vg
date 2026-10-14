"""Unit tests for final media validation (Req 9.1-9.5, 7.7).

Covers every decision path of ``validate_final``:

- both streams present + size > 0 -> ``success=True`` with both stream flags set
  (Req 9.1, 9.2, 9.4).
- missing file -> ``success=False`` naming the "file exists" check (Req 9.1, 9.3).
- zero-byte file -> ``success=False`` naming the "size > 0 bytes" check (Req 9.1, 9.3).
- ffprobe reports no video stream -> ``success=False`` with ``has_video_stream``
  False (Req 9.2, 9.3).
- ffprobe reports no audio stream -> ``success=False`` with ``has_audio_stream``
  False (Req 9.2, 9.3).
- ffprobe non-zero exit / timeout -> ``success=False`` naming the "decodes"
  check (Req 9.2, 9.3, 9.5).

``shutil.which`` and ``subprocess.run`` are patched on ``vg.main`` so no real
ffprobe process is ever spawned. Each ffprobe invocation is asserted to use an
argument list (Req 7.6-style invariant).
"""
import subprocess
from pathlib import Path

from vg.main import format_final_report, validate_final


class _Completed:
    """Minimal stand-in for ``subprocess.CompletedProcess``."""

    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _streams_json(*codec_types: str) -> str:
    """Build an ffprobe ``-of json`` stream listing for the given codec types."""
    items = ", ".join(f'{{"codec_type": "{ct}"}}' for ct in codec_types)
    return f'{{"streams": [{items}]}}'


def _final_file(tmp_path: Path, *, nbytes: int = 16) -> Path:
    """Create a non-empty final.mp4 placeholder and return its path."""
    path = tmp_path / "final.mp4"
    path.write_bytes(b"\x00" * nbytes)
    return path


def _patch_ffprobe(monkeypatch, run):
    """Patch shutil.which to resolve ffprobe and subprocess.run to ``run``."""
    monkeypatch.setattr("vg.main.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("vg.main.subprocess.run", run)


def test_success_both_streams_present(tmp_path, monkeypatch):
    # File exists, non-empty, decodes with a video AND audio stream -> success.
    path = _final_file(tmp_path)
    recorded = {}

    def _run(args, **kwargs):
        assert isinstance(args, list), "ffprobe must use an argument list"
        recorded["args"] = args
        return _Completed(returncode=0, stdout=_streams_json("video", "audio"))

    _patch_ffprobe(monkeypatch, _run)

    result = validate_final(path)

    assert result.success is True
    assert result.has_video_stream is True
    assert result.has_audio_stream is True
    assert result.detail is None
    # ffprobe invoked with an argument list listing stream codec types.
    assert recorded["args"][0] == "ffprobe"
    assert "stream=codec_type" in recorded["args"]
    assert str(path) in recorded["args"]


def test_missing_file_names_exists_check(tmp_path, monkeypatch):
    # final.mp4 absent -> fail naming the exists check; ffprobe never runs (Req 9.1, 9.3).
    missing = tmp_path / "final.mp4"

    def _run(args, **kwargs):
        raise AssertionError("ffprobe must not run when the file is missing")

    _patch_ffprobe(monkeypatch, _run)

    result = validate_final(missing)

    assert result.success is False
    assert result.has_video_stream is False
    assert result.has_audio_stream is False
    assert "exists" in (result.detail or "").lower()


def test_zero_byte_file_names_size_check(tmp_path, monkeypatch):
    # Zero-byte final.mp4 -> fail naming the size check; ffprobe never runs (Req 9.1, 9.3).
    path = tmp_path / "final.mp4"
    path.write_bytes(b"")

    def _run(args, **kwargs):
        raise AssertionError("ffprobe must not run for a 0-byte file")

    _patch_ffprobe(monkeypatch, _run)

    result = validate_final(path)

    assert result.success is False
    assert result.has_video_stream is False
    assert result.has_audio_stream is False
    assert "0 bytes" in (result.detail or "")


def test_no_video_stream(tmp_path, monkeypatch):
    # Decodes but only an audio stream -> fail, has_video_stream False (Req 9.2, 9.3).
    path = _final_file(tmp_path)

    def _run(args, **kwargs):
        assert isinstance(args, list)
        return _Completed(returncode=0, stdout=_streams_json("audio"))

    _patch_ffprobe(monkeypatch, _run)

    result = validate_final(path)

    assert result.success is False
    assert result.has_video_stream is False
    assert result.has_audio_stream is True
    assert "video stream" in (result.detail or "").lower()


def test_no_audio_stream(tmp_path, monkeypatch):
    # Decodes but only a video stream -> fail, has_audio_stream False (Req 9.2, 9.3).
    path = _final_file(tmp_path)

    def _run(args, **kwargs):
        assert isinstance(args, list)
        return _Completed(returncode=0, stdout=_streams_json("video"))

    _patch_ffprobe(monkeypatch, _run)

    result = validate_final(path)

    assert result.success is False
    assert result.has_video_stream is True
    assert result.has_audio_stream is False
    assert "audio stream" in (result.detail or "").lower()


def test_ffprobe_nonzero_exit_names_decode_check(tmp_path, monkeypatch):
    # ffprobe exits non-zero -> cannot decode -> fail naming the decode check (Req 9.2, 9.3).
    path = _final_file(tmp_path)

    def _run(args, **kwargs):
        assert isinstance(args, list)
        return _Completed(returncode=1, stderr="corrupt")

    _patch_ffprobe(monkeypatch, _run)

    result = validate_final(path)

    assert result.success is False
    assert result.has_video_stream is False
    assert result.has_audio_stream is False
    assert "decode" in (result.detail or "").lower()


def test_ffprobe_timeout_names_decode_check(tmp_path, monkeypatch):
    # ffprobe times out within the budget -> treated as no-decode (Req 9.3, 9.5).
    path = _final_file(tmp_path)

    def _run(args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args, timeout=kwargs.get("timeout", 60))

    _patch_ffprobe(monkeypatch, _run)

    result = validate_final(path, timeout_s=60)

    assert result.success is False
    assert result.has_video_stream is False
    assert result.has_audio_stream is False
    assert "decode" in (result.detail or "").lower()


def test_ffprobe_missing_from_path_fails_decode(tmp_path, monkeypatch):
    # ffprobe not on PATH -> cannot confirm decode -> fail (Req 9.2).
    path = _final_file(tmp_path)
    monkeypatch.setattr("vg.main.shutil.which", lambda name: None)
    monkeypatch.setattr(
        "vg.main.subprocess.run",
        lambda args, **kwargs: (_ for _ in ()).throw(
            AssertionError("ffprobe must not run when missing from PATH")
        ),
    )

    result = validate_final(path)

    assert result.success is False
    assert "decode" in (result.detail or "").lower()


def test_timeout_s_is_passed_to_ffprobe(tmp_path, monkeypatch):
    # The timeout budget is forwarded to the ffprobe subprocess (Req 9.5).
    path = _final_file(tmp_path)
    recorded = {}

    def _run(args, **kwargs):
        recorded["timeout"] = kwargs.get("timeout")
        return _Completed(returncode=0, stdout=_streams_json("video", "audio"))

    _patch_ffprobe(monkeypatch, _run)

    validate_final(path, timeout_s=42)

    assert recorded["timeout"] == 42


def test_format_report_success_lists_all_checks_as_pass(tmp_path, monkeypatch):
    # On success the report prints the absolute path and every check as PASS (Req 9.4, 7.7).
    path = _final_file(tmp_path)

    def _run(args, **kwargs):
        return _Completed(returncode=0, stdout=_streams_json("video", "audio"))

    _patch_ffprobe(monkeypatch, _run)

    result = validate_final(path)
    report = format_final_report(path, result)

    assert str(path.resolve()) in report
    assert report.count("[PASS]") == 5
    assert "[FAIL]" not in report
    assert "has video stream" in report
    assert "has audio stream" in report


def test_format_report_failure_marks_failing_check(tmp_path, monkeypatch):
    # On failure the report marks exactly the failing check FAIL (Req 7.7, 9.3).
    path = _final_file(tmp_path)

    def _run(args, **kwargs):
        return _Completed(returncode=0, stdout=_streams_json("video"))

    _patch_ffprobe(monkeypatch, _run)

    result = validate_final(path)
    report = format_final_report(path, result)

    assert "[FAIL] has audio stream" in report
    # Earlier checks (exists, size, decode, video stream) are reported as PASS.
    assert "[PASS] has video stream" in report
