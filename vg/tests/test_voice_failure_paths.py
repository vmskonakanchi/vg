"""Dedicated failure-path unit tests for generate_voiceover (Task 9.6).

Tag: Feature: engineering-video-generator, Task 9.6
Validates: Requirements 5.2, 5.5, 5.7, 5.10, 13.1, 13.2, 13.4

This file is the dedicated FAILURE-PATH coverage required by Requirement 13
for the voice stage. Each test drives a distinct abort branch of
``generate_voiceover`` and asserts BOTH:

  * an observable error indication (Req 13.2): a ``VoiceoverError`` is raised
    AND ``voice_report.json`` records ``success == False`` with the specific
    ``failure_kind`` (and, for the config branch, the named missing setting);
  * the expected artifact state of ``voiceover.wav`` (Req 13.2): NOT written
    for the missing-narration / config / provider branches, and RETAINED for
    the audio-validation branches.

All tests are deterministic (Req 13.1): they use a FAKE ``TTSProvider`` that
makes no network calls and never constructs the real OpenAI client (Req 13.4),
and they monkeypatch the audio-validation seam ``_measure_non_silent_seconds``
so no ffmpeg decode of a real audio file is ever needed. Each test gets a fresh
``tmp_path`` and builds ``Config`` with ``_env_file=None`` so the developer's
ambient ``.env`` is never read.
"""
import json

import pytest

from vg import generate_voice
from vg.generate_voice import VoiceoverError, generate_voiceover
from vg.models import Config, Scene, Script, VoiceReport


# --- fakes & fixtures ------------------------------------------------------


class _FakeTTSProvider:
    """A fake ``TTSProvider`` that records whether ``synthesize`` was called.

    Satisfies the vendor-neutral Protocol the Voice_Module depends on while
    making zero network calls and never constructing the real OpenAI client
    (Req 13.4). It either returns canned bytes or raises a canned exception so
    the provider branches are exercised deterministically (Req 13.1). The
    ``called`` flag / ``calls`` list let a test assert the provider was NOT
    reached on the pre-synthesis abort branches (Req 5.2, 5.5).
    """

    def __init__(
        self, audio: bytes = b"RIFFfake-wav-bytes", exc: Exception | None = None
    ) -> None:
        self._audio = audio
        self._exc = exc
        self.calls: list[dict] = []

    @property
    def called(self) -> bool:
        return bool(self.calls)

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

    ``_env_file=None`` keeps the test hermetic: the real ``.env`` is never
    read, so the config-failure branch is reached only when a test explicitly
    blanks out a required setting via ``overrides``.
    """
    base = {
        "openrouter_api_key": "sk-test-key",
        "llm_model": "llm:online",
        "tts_provider": "elevenlabs",
        "tts_model": "eleven-tts",
        "tts_voice": "rachel",
    }
    base.update(overrides)
    return Config(_env_file=None, **base)


def _read_report(output_dir) -> VoiceReport:
    text = (output_dir / "voice_report.json").read_text(encoding="utf-8")
    return VoiceReport.model_validate(json.loads(text))


# --- 1. missing narration (no wav, provider not called) --------------------


def test_missing_narration_aborts_without_wav_or_provider_call(
    tmp_path, monkeypatch
) -> None:
    """Whitespace-only narration -> missing_narration, no wav, provider untouched (Req 5.2)."""
    # Patch the seam defensively so an accidental fall-through would not try a
    # real decode; the missing-narration branch must abort well before this.
    monkeypatch.setattr(generate_voice, "_measure_non_silent_seconds", lambda p: 1.5)
    provider = _FakeTTSProvider()
    script = _script("   ", "\n\t ")  # concatenates to whitespace only

    with pytest.raises(VoiceoverError) as excinfo:
        generate_voiceover(script, tmp_path, provider, _config())

    # Observable error indication (Req 13.2): raised error carries the report.
    assert excinfo.value.report.failure_kind == "missing_narration"
    # voiceover.wav NOT written and provider never reached (Req 5.2).
    assert not (tmp_path / "voiceover.wav").exists()
    assert provider.called is False
    # Persisted report records the failure (Req 13.2).
    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failure_kind == "missing_narration"
    assert report.audio_path is None


# --- 2. missing TTS config (no wav, provider not called, setting named) -----


@pytest.mark.parametrize("blank_field", ["tts_voice", "tts_model", "tts_provider"])
def test_missing_tts_config_names_setting_without_wav(
    tmp_path, monkeypatch, blank_field
) -> None:
    """A blank TTS setting -> config failure naming it, no wav, provider untouched (Req 5.5)."""
    monkeypatch.setattr(generate_voice, "_measure_non_silent_seconds", lambda p: 1.5)
    provider = _FakeTTSProvider()
    script = _script("Some narration.")

    with pytest.raises(VoiceoverError) as excinfo:
        generate_voiceover(
            script, tmp_path, provider, _config(**{blank_field: ""})
        )

    assert excinfo.value.report.failure_kind == "config"
    assert not (tmp_path / "voiceover.wav").exists()
    assert provider.called is False
    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failure_kind == "config"
    # The specific missing setting is named in the detail (Req 5.5).
    assert blank_field in (report.detail or "")
    assert report.audio_path is None


# --- 3. provider raises (no wav) -------------------------------------------


def test_provider_exception_records_provider_failure_without_wav(
    tmp_path, monkeypatch
) -> None:
    """provider.synthesize raising -> provider failure, no wav written (Req 5.7)."""
    monkeypatch.setattr(generate_voice, "_measure_non_silent_seconds", lambda p: 1.5)
    provider = _FakeTTSProvider(exc=RuntimeError("boom: upstream TTS error"))
    script = _script("Some narration.")

    with pytest.raises(VoiceoverError) as excinfo:
        generate_voiceover(script, tmp_path, provider, _config())

    assert excinfo.value.report.failure_kind == "provider"
    # The provider WAS reached, but no wav is written on failure (Req 5.7).
    assert provider.called is True
    assert not (tmp_path / "voiceover.wav").exists()
    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failure_kind == "provider"
    assert report.audio_path is None


# --- 4. provider returns no audio (no wav) ---------------------------------


def test_provider_no_audio_records_provider_failure_without_wav(
    tmp_path, monkeypatch
) -> None:
    """provider returning b'' -> provider failure, no wav written (Req 5.7)."""
    monkeypatch.setattr(generate_voice, "_measure_non_silent_seconds", lambda p: 1.5)
    provider = _FakeTTSProvider(audio=b"")
    script = _script("Some narration.")

    with pytest.raises(VoiceoverError) as excinfo:
        generate_voiceover(script, tmp_path, provider, _config())

    assert excinfo.value.report.failure_kind == "provider"
    assert provider.called is True
    assert not (tmp_path / "voiceover.wav").exists()
    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failure_kind == "provider"
    assert report.audio_path is None


# --- 5. audio validation: too little non-silence (wav RETAINED) ------------


def test_audio_validation_too_little_speech_retains_wav(
    tmp_path, monkeypatch
) -> None:
    """< 0.5 s non-silent speech -> audio_validation failure, partial wav RETAINED (Req 5.10)."""
    # Below the 0.5 s minimum but a successful (non-raising) measurement.
    monkeypatch.setattr(generate_voice, "_measure_non_silent_seconds", lambda p: 0.2)
    monkeypatch.setattr(generate_voice, "_mp3_to_wav_bytes", lambda b: b)
    provider = _FakeTTSProvider(audio=b"RIFFtiny-clip")
    script = _script("Some narration.")

    with pytest.raises(VoiceoverError) as excinfo:
        generate_voiceover(script, tmp_path, provider, _config())

    assert excinfo.value.report.failure_kind == "audio_validation"
    # The partial output is RETAINED for inspection (Req 5.10).
    wav = tmp_path / "voiceover.wav"
    assert wav.exists()
    assert wav.read_bytes() == b"RIFFtiny-clip"
    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failure_kind == "audio_validation"
    assert report.audio_path is not None
    assert report.non_silent_seconds == 0.2


# --- 6. audio validation: decode raises (wav RETAINED) ---------------------


def test_audio_validation_decode_failure_retains_wav(tmp_path, monkeypatch) -> None:
    """A decode error from the seam -> audio_validation failure, partial wav RETAINED (Req 5.10)."""

    def _boom(_path):
        raise ValueError("cannot decode audio stream")

    monkeypatch.setattr(generate_voice, "_measure_non_silent_seconds", _boom)
    monkeypatch.setattr(generate_voice, "_mp3_to_wav_bytes", lambda b: b)
    provider = _FakeTTSProvider(audio=b"not-really-a-wav")
    script = _script("Some narration.")

    with pytest.raises(VoiceoverError) as excinfo:
        generate_voiceover(script, tmp_path, provider, _config())

    assert excinfo.value.report.failure_kind == "audio_validation"
    wav = tmp_path / "voiceover.wav"
    assert wav.exists()  # partial output retained even though decode failed
    assert wav.read_bytes() == b"not-really-a-wav"
    report = _read_report(tmp_path)
    assert report.success is False
    assert report.failure_kind == "audio_validation"
    assert report.audio_path is not None
    assert report.non_silent_seconds is None
