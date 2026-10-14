"""Property test for the audio validity rule.

Feature: engineering-video-generator, Property 12
Property 12: Audio validity matches the decode-and-non-silence rule.
Validates: Requirements 5.9

The Voice_Module validates the saved ``voiceover.wav`` through a single seam,
``generate_voice._measure_non_silent_seconds``. Audio is VALID iff it decodes
AND has at least ``_MIN_NON_SILENT_SECONDS`` (0.5 s) of non-silent speech
(Req 5.9). This test asserts that exact biconditional by driving
``generate_voiceover`` with a FAKE ``TTSProvider`` (non-empty audio bytes, no
network, no real OpenAI client) and monkeypatching the measurement seam so no
ffmpeg/pydub decode ever runs.

For each generated ``(decodes, non_silent_seconds)`` pair:

- ``decodes is False``  -> the seam raises (a decode failure). The call must
  raise :class:`~vg.generate_voice.VoiceoverError` with
  ``failure_kind == "audio_validation"`` and the partial ``voiceover.wav`` is
  RETAINED for inspection (Req 5.10); ``non_silent_seconds`` is unknown (None).
- ``decodes is True``   -> the seam returns ``non_silent_seconds``:
    * VALID  (>= 0.5 s) -> returns the wav path, ``voice_report.success`` is
      True, and the measured ``non_silent_seconds`` is recorded.
    * INVALID (< 0.5 s)  -> raises ``VoiceoverError`` with
      ``failure_kind == "audio_validation"``, the wav is retained, and the
      measured ``non_silent_seconds`` is recorded.

The overall assertion is the biconditional: success iff
``decodes and non_silent_seconds >= _MIN_NON_SILENT_SECONDS``. The comparison
mirrors the implementation exactly (``< _MIN_NON_SILENT_SECONDS``), so a value
of exactly 0.5 s is VALID. The generated range brackets the 0.5 s boundary with
values just below, exactly on, and just above it so the float boundary is
exercised directly.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vg import generate_voice
from vg.generate_voice import (
    VoiceoverError,
    _MIN_NON_SILENT_SECONDS,
    generate_voiceover,
)
from vg.models import Config, Scene, Script, VoiceReport


# --------------------------------------------------------------------------- #
# Fakes & helpers
# --------------------------------------------------------------------------- #


class _FakeTTSProvider:
    """A fake ``TTSProvider`` returning canned, non-empty audio bytes.

    Satisfies the vendor-neutral Protocol the Voice_Module depends on without
    touching the network or constructing the real OpenAI client (Req 13.4).
    """

    def __init__(self, audio: bytes = b"RIFFfake-wav-bytes") -> None:
        self._audio = audio

    def synthesize(self, text: str, model: str, voice: str, timeout_s: int) -> bytes:
        return self._audio


def _script() -> Script:
    """A valid Script: >= 1 scene with non-empty narration (Req 1.5)."""
    scene = Scene(
        scene_id="sc0",
        title="Scene sc0",
        narration="Some non-empty narration.",
        visual_description="a diagram",
        technical_claims=["c1"],
        source_ids=["s1"],
    )
    return Script(scenes=[scene])


def _config() -> Config:
    """A Config with all required TTS settings present, ignoring ambient .env.

    ``_env_file=None`` ensures the test does not read the repo's .env, so the
    config-failure branch is never hit and only the audio-validation rule is
    exercised.
    """
    return Config(
        openrouter_api_key="sk-test-key",
        llm_model="llm:online",
        tts_provider="elevenlabs",
        tts_model="eleven-tts",
        tts_voice="rachel",
        _env_file=None,
    )


def _read_report(output_dir: Path) -> VoiceReport:
    text = (output_dir / "voice_report.json").read_text(encoding="utf-8")
    return VoiceReport.model_validate(json.loads(text))


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #
# non_silent_seconds spans 0.0 .. 5.0, with explicit boundary samples just
# below, exactly on, and just above the 0.5 s threshold so the biconditional's
# float boundary is covered directly.
_NON_SILENT_SECONDS = st.one_of(
    st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    st.sampled_from([0.0, 0.4999, 0.5, 0.5001, 0.49, 0.51, 1.0, 5.0]),
)


# --------------------------------------------------------------------------- #
# Property 12 - audio validity biconditional
# --------------------------------------------------------------------------- #


@settings(max_examples=200)
@given(decodes=st.booleans(), non_silent_seconds=_NON_SILENT_SECONDS)
def test_audio_validity_matches_decode_and_non_silence_rule(
    decodes: bool,
    non_silent_seconds: float,
) -> None:
    """Feature: engineering-video-generator, Property 12.

    Audio is VALID iff it decodes AND has >= 0.5 s of non-silent speech
    (Req 5.9). Driving ``generate_voiceover`` with a fake provider and the
    patched measurement seam, success holds exactly when
    ``decodes and non_silent_seconds >= _MIN_NON_SILENT_SECONDS``; on any
    validation failure the partial ``voiceover.wav`` is retained (Req 5.10).
    """
    provider = _FakeTTSProvider(audio=b"RIFFsome-audio")
    config = _config()
    script = _script()

    # The exact rule the implementation applies (impl uses `< _MIN`, so a value
    # of exactly 0.5 is valid). Mirror it precisely for the biconditional.
    expected_valid = decodes and non_silent_seconds >= _MIN_NON_SILENT_SECONDS

    # Per-example temp dir in the test body so each run starts fresh.
    with tempfile.TemporaryDirectory() as tmp_dir:
        output_dir = Path(tmp_dir)
        wav_path = output_dir / "voiceover.wav"

        if decodes:
            # Seam returns the measured non-silent length.
            def _seam(_path: Path, _value: float = non_silent_seconds) -> float:
                return _value
        else:
            # Seam raises -> simulate a decode failure.
            def _seam(_path: Path) -> float:
                raise ValueError("cannot decode audio")

        # Patch the seam directly on the module object (not via monkeypatch,
        # which is function-scoped and would restore between Hypothesis
        # examples unpredictably). We restore it ourselves in `finally`.
        original_seam = generate_voice._measure_non_silent_seconds
        generate_voice._measure_non_silent_seconds = _seam
        # The provider now returns mp3; stub the transcode seam to a pass-through
        # so this property drives decode/non-silence behavior through
        # _measure_non_silent_seconds alone (no real ffmpeg).
        original_transcode = generate_voice._mp3_to_wav_bytes
        generate_voice._mp3_to_wav_bytes = lambda b: b
        try:
            if expected_valid:
                result = generate_voiceover(script, output_dir, provider, config)

                # VALID: returns the wav path and records a success report.
                assert result == wav_path
                assert wav_path.exists()
                report = _read_report(output_dir)
                assert report.success is True
                assert report.failure_kind is None
                assert report.non_silent_seconds == non_silent_seconds
            else:
                with pytest.raises(VoiceoverError) as excinfo:
                    generate_voiceover(script, output_dir, provider, config)

                # INVALID: audio_validation failure, partial wav RETAINED.
                report = excinfo.value.report
                assert report.success is False
                assert report.failure_kind == "audio_validation"
                assert wav_path.exists()  # retained for inspection (Req 5.10)

                # The persisted report matches the raised report.
                persisted = _read_report(output_dir)
                assert persisted.success is False
                assert persisted.failure_kind == "audio_validation"

                if decodes:
                    # Decoded but too little speech -> measured length recorded.
                    assert report.non_silent_seconds == non_silent_seconds
                else:
                    # Did not decode -> non-silent length is unknown.
                    assert report.non_silent_seconds is None
        finally:
            generate_voice._measure_non_silent_seconds = original_seam
            generate_voice._mp3_to_wav_bytes = original_transcode
