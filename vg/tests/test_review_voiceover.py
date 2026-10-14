"""Unit tests for review_voiceover (Task 9.3).

Tag: Feature: engineering-video-generator, Task 9.3
Validates: Requirements 6.1

review_voiceover only exposes the audio path to the CLI gate: it confirms the
file exists (and is non-empty) and returns a bool. The approval decision lives
in main.py, so these tests assert ONLY the fast filesystem availability check,
not any prompting or approval behavior.
"""
from pathlib import Path

from vg.generate_voice import review_voiceover


def test_returns_true_when_audio_file_exists(tmp_path: Path) -> None:
    """A present, non-empty audio file is available for review -> True."""
    audio_path = tmp_path / "voiceover.wav"
    audio_path.write_bytes(b"RIFFfake-wav-bytes")

    assert review_voiceover(audio_path) is True


def test_returns_false_when_audio_file_missing(tmp_path: Path) -> None:
    """A path that does not exist is not available for review -> False."""
    audio_path = tmp_path / "does_not_exist.wav"

    assert review_voiceover(audio_path) is False


def test_returns_false_when_audio_file_empty(tmp_path: Path) -> None:
    """An empty (0-byte) file has nothing to review -> False."""
    audio_path = tmp_path / "voiceover.wav"
    audio_path.write_bytes(b"")

    assert review_voiceover(audio_path) is False
