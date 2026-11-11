"""Core media and configuration utilities for VG."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from pydantic import ValidationError

from vg.models import Config, ConfigError, FinalValidation

_FINAL_CHECK_EXISTS = "file exists"
_FINAL_CHECK_NONEMPTY = "size > 0 bytes"
_FINAL_CHECK_DECODES = "decodes as video"
_FINAL_CHECK_VIDEO = "has video stream"
_FINAL_CHECK_AUDIO = "has audio stream"

_FINAL_CHECK_ORDER = (
    _FINAL_CHECK_EXISTS,
    _FINAL_CHECK_NONEMPTY,
    _FINAL_CHECK_DECODES,
    _FINAL_CHECK_VIDEO,
    _FINAL_CHECK_AUDIO,
)


def load_config() -> Config:
    """Load Config from the environment / .env."""
    try:
        return Config()
    except ValidationError as exc:
        names = ", ".join(".".join(str(p) for p in err["loc"]) for err in exc.errors())
        raise ConfigError(f"Invalid configuration; offending value(s): {names}") from exc


def check_ffmpeg_available(timeout_s: int = 5) -> bool:
    """Return whether an FFmpeg executable is usable on PATH."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        return False
    try:
        completed = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return completed.returncode == 0


def probe_duration(path: Path, timeout_s: int = 60) -> float | None:
    """Return the container duration of media file in seconds, or None."""
    if shutil.which("ffprobe") is None:
        return None
    try:
        completed = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if completed.returncode != 0:
        return None
    try:
        probed = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError:
        return None
    raw = (probed.get("format") or {}).get("duration")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _probe_stream_types(path: Path, timeout_s: int) -> list[str] | None:
    """Return the list of codec_type values for every stream in path."""
    if shutil.which("ffprobe") is None:
        return None
    try:
        completed = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "stream=codec_type",
                "-of", "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if completed.returncode != 0:
        return None
    try:
        probed = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError:
        return None
    streams = probed.get("streams")
    if not isinstance(streams, list):
        return None
    return [stream.get("codec_type") for stream in streams if isinstance(stream, dict)]


def validate_final(path: Path, timeout_s: int = 60) -> FinalValidation:
    """Validate assembled final.mp4 with ffprobe."""
    if not path.is_file():
        return FinalValidation(
            success=False,
            has_video_stream=False,
            has_audio_stream=False,
            detail=f"{_FINAL_CHECK_EXISTS} failed: {path} does not exist.",
        )

    try:
        size = path.stat().st_size
    except OSError as exc:
        return FinalValidation(
            success=False,
            has_video_stream=False,
            has_audio_stream=False,
            detail=f"{_FINAL_CHECK_NONEMPTY} failed: cannot stat {path}: {exc}.",
        )
    if size == 0:
        return FinalValidation(
            success=False,
            has_video_stream=False,
            has_audio_stream=False,
            detail=f"{_FINAL_CHECK_NONEMPTY} failed: {path} is 0 bytes.",
        )

    stream_types = _probe_stream_types(path, timeout_s)
    if stream_types is None:
        return FinalValidation(
            success=False,
            has_video_stream=False,
            has_audio_stream=False,
            detail=f"{_FINAL_CHECK_DECODES} failed: {path} did not decode within {timeout_s}s.",
        )

    has_video = "video" in stream_types
    has_audio = "audio" in stream_types

    if not has_video:
        return FinalValidation(
            success=False,
            has_video_stream=False,
            has_audio_stream=has_audio,
            detail=f"{_FINAL_CHECK_VIDEO} failed: no video stream found in {path}.",
        )

    if not has_audio:
        return FinalValidation(
            success=False,
            has_video_stream=True,
            has_audio_stream=False,
            detail=f"{_FINAL_CHECK_AUDIO} failed: no audio stream found in {path}.",
        )

    return FinalValidation(
        success=True,
        has_video_stream=True,
        has_audio_stream=True,
        detail=None,
    )


def format_final_report(path: Path, result: FinalValidation) -> str:
    """Format human-readable final-validation report."""
    lines = [f"final.mp4: {path.resolve()}"]
    if result.success:
        lines.append("Final validation: PASS")
        for name in _FINAL_CHECK_ORDER:
            lines.append(f"  [PASS] {name}")
        return "\n".join(lines)

    lines.append("Final validation: FAIL")
    detail = result.detail or ""
    for name in _FINAL_CHECK_ORDER:
        if name in detail:
            lines.append(f"  [FAIL] {name} - {detail}")
            break
        lines.append(f"  [PASS] {name}")
    return "\n".join(lines)
