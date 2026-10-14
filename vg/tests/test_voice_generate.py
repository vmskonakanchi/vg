"""Smoke tests for generate_voiceover (Task 9.2).

Tag: Feature: engineering-video-generator, Task 9.2
Validates: Requirements 5.1, 5.2, 5.3, 5.5, 5.7, 5.8, 5.9, 5.10

These tests use a FAKE TTSProvider (no network, no real OpenAI client) and
monkeypatch the audio-validation seam `_measure_non_silent_seconds` so they
need neither ffmpeg nor a real audio file. They cover the happy path plus each
abort branch, asserting the voiceover.wav written-vs-not state and the recorded
voice_report.json contents. The exhaustive failure-path/property coverage lives
in separate tasks (9.4, 9.5, 9.6); these are implementation smoke tests.
"""
import json

import pytest

from vg import generate_voice
from vg.generate_voice import (
    VoiceoverError,
    build_narration_text,
    generate_voiceover,
)
from vg.models import Config, Scene, Script, VoiceReport


# --- fakes & fixtures ------------------------------------------------------


class _FakeTTSProvider:
    """A fake TTSProvider: records calls, returns canned bytes or raises.

    Never touches the network and never constructs the real OpenAI client,
    satisfying the vendor-neutral Protocol the Voice_Module depends on.
    """

    def __init__(self, audio: bytes = b"RIFFfake-wav-bytes", exc: Exception | None = None) -> None:
        self._audio = audio
        self._exc = exc
        self.calls: list[dict] = []

    def synthesize(self, text: str, model: str, voice: str, timeout_s: int) -> bytes:
        self.calls.append(
            {"text": text, "model": model, "voice": voice, "timeout_s": timeout_s}
        )
        if self._exc is not None:
            raise self._exc
        return self._audio


def _scene(scene_id: str, narration: str) -> Scene:
    return Scene(
        scene_id=scene_id,
        title=f"Scene {scene_id}",
        narration=narration,
        visual_description="a diagram",
        technical_claims=["c1"],
        source_ids=["s1"],
    )


def _script(*narrations: str) -> Script:
    scenes = [_scene(f"sc{i}", n) for i, n in enumerate(narrations)]
    return Script(scenes=scenes)


def _config(**overrides) -> Config:
    """Build a Config with all required TTS settings present by default.

    Avoids reading the ambient .env by passing explicit values; overrides let a
    test blank out a specific TTS setting to exercise the config-failure branch.
    """
    base = {
        "openrouter_api_key": "sk-test-key",
        "llm_model": "llm:online",
        "tts_provider": "elevenlabs",
        "tts_model": "eleven-tts",
        "tts_voice": "rachel",
    }
    base.update(overrides)
    return Config(**base)


def _read_report(output_dir) -> VoiceReport:
    text = (output_dir / "voice_report.json").read_text(encoding="utf-8")
    return VoiceReport.model_validate(json.loads(text))


# --- narration concatenation ----------------------------------------------


def test_build_narration_text_joins_scenes_in_order() -> None:
    """Scene narration is concatenated in order, verbatim (Req 5.3)."""
    script = _script("First line.", "Second line.", "Third line.")
    assert build_narration_text(script) == "First line.\nSecond line.\nThird line."


# --- success path ----------------------------------------------------------


def test_success_writes_wav_and_success_report(tmp_path, monkeypatch) -> None:
    """Happy path writes voiceover.wav and a success voice_report.json (Req 5.8, 5.9)."""
    monkeypatch.setattr(generate_voice, "_measure_non_silent_seconds", lambda p: 1.5)
    # Pass-through transcode seam: the provider returns mp3, which the real
    # _mp3_to_wav_bytes would decode via ffmpeg. Tests inject sentinel bytes and
    # assert on them, so we stub the transcode to a no-op.
    monkeypatch.setattr(generate_voice, "_mp3_to_wav_bytes", lambda b: b)
    provider = _FakeTTSProvider(audio=b"RIFFsome-audio")
    script = _script("Hello world.", "Goodbye world.")

    result = generate_voiceover(script, tmp_path, provider, _config())

    wav = tmp_path / "voiceover.wav"
    assert result == wav
    assert wav.exists()
    assert wav.read_bytes() == b"RIFFsome-audio"

    report = _read_report(tmp_path)
    assert report.success is True
    assert report.failure_kind is None
    assert report.non_silent_seconds == 1.5
    assert report.narration_chars == len("Hello world.\nGoodbye world.")
    # Narration submitted verbatim as the exact concatenation.
    assert provider.calls[0]["text"] == "Hello world.\nGoodbye world."
    assert provider.calls[0]["model"] == "eleven-tts"
    assert provider.calls[0]["voice"] == "rachel"
    assert provider.calls[0]["timeout_s"] == 120


# --- missing narration -----------------------------------------------------


def test_missing_narration_aborts_without_wav(tmp_path, monkeypatch) -> None:
    """Empty narration aborts, skips voiceover.wav, records missing_narration (Req 5.2)."""
    monkeypatch.setattr(generate_voice, "_measure_non_silent_seconds", lambda p: 1.5)
    provider = _FakeTTSProvider()
    script = _script("   ", "\n")  # whitespace-only -> no narration

    with pytest.raises(VoiceoverError):
        generate_voiceover(script, tmp_path, provider, _config())

    assert not (tmp_path / "voiceover.wav").exists()
    assert provider.calls == []  # provider never called
    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failure_kind == "missing_narration"
    assert report.audio_path is None


# --- missing TTS config ----------------------------------------------------


def test_missing_tts_config_names_setting(tmp_path, monkeypatch) -> None:
    """A blank TTS voice aborts, skips the wav, names the setting (Req 5.5)."""
    monkeypatch.setattr(generate_voice, "_measure_non_silent_seconds", lambda p: 1.5)
    provider = _FakeTTSProvider()
    script = _script("Some narration.")

    with pytest.raises(VoiceoverError):
        generate_voiceover(script, tmp_path, provider, _config(tts_voice=""))

    assert not (tmp_path / "voiceover.wav").exists()
    assert provider.calls == []
    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failure_kind == "config"
    assert "tts_voice" in (report.detail or "")


# --- provider failure ------------------------------------------------------


def test_provider_exception_records_provider_failure(tmp_path, monkeypatch) -> None:
    """A provider that raises aborts without a wav, recording provider failure (Req 5.7)."""
    monkeypatch.setattr(generate_voice, "_measure_non_silent_seconds", lambda p: 1.5)
    provider = _FakeTTSProvider(exc=RuntimeError("boom"))
    script = _script("Some narration.")

    with pytest.raises(VoiceoverError):
        generate_voiceover(script, tmp_path, provider, _config())

    assert not (tmp_path / "voiceover.wav").exists()
    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failure_kind == "provider"


def test_provider_no_audio_records_provider_failure(tmp_path, monkeypatch) -> None:
    """A provider returning no bytes aborts without a wav (Req 5.7)."""
    monkeypatch.setattr(generate_voice, "_measure_non_silent_seconds", lambda p: 1.5)
    provider = _FakeTTSProvider(audio=b"")
    script = _script("Some narration.")

    with pytest.raises(VoiceoverError):
        generate_voiceover(script, tmp_path, provider, _config())

    assert not (tmp_path / "voiceover.wav").exists()
    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failure_kind == "provider"


# --- audio validation failure (partial retained) --------------------------


def test_audio_validation_failure_retains_partial_wav(tmp_path, monkeypatch) -> None:
    """Too little non-silent speech fails validation but retains the wav (Req 5.10)."""
    monkeypatch.setattr(generate_voice, "_measure_non_silent_seconds", lambda p: 0.2)
    monkeypatch.setattr(generate_voice, "_mp3_to_wav_bytes", lambda b: b)
    provider = _FakeTTSProvider(audio=b"RIFFtiny")
    script = _script("Some narration.")

    with pytest.raises(VoiceoverError):
        generate_voiceover(script, tmp_path, provider, _config())

    wav = tmp_path / "voiceover.wav"
    assert wav.exists()  # partial output retained for inspection
    assert wav.read_bytes() == b"RIFFtiny"
    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failure_kind == "audio_validation"
    assert report.audio_path is not None
    assert report.non_silent_seconds == 0.2


def test_audio_decode_failure_retains_partial_wav(tmp_path, monkeypatch) -> None:
    """A decode error is an audio_validation failure that retains the wav (Req 5.10)."""
    def _boom(_path):
        raise ValueError("cannot decode")

    monkeypatch.setattr(generate_voice, "_measure_non_silent_seconds", _boom)
    monkeypatch.setattr(generate_voice, "_mp3_to_wav_bytes", lambda b: b)
    provider = _FakeTTSProvider(audio=b"not-a-wav")
    script = _script("Some narration.")

    with pytest.raises(VoiceoverError):
        generate_voiceover(script, tmp_path, provider, _config())

    assert (tmp_path / "voiceover.wav").exists()
    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failure_kind == "audio_validation"
    assert report.non_silent_seconds is None
