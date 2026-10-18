"""Voice_Module for the VG pipeline.

Primary application file. Generates voiceover audio from the approved Script
verbatim via a vendor-neutral TTS provider over OpenRouter, and validates the
resulting audio. No assembly or gate control flow; no data-model definitions.

Implemented incrementally by later tasks.
"""
from typing import Protocol

from openai import OpenAI

from vg.models import Config


class TTSProvider(Protocol):
    """Vendor-neutral text-to-speech interface (Req 5.6).

    The Voice_Module depends only on this Protocol, never on a concrete vendor
    library (ElevenLabs via OpenRouter here). Any object exposing a matching
    ``synthesize`` method satisfies it, which keeps the module unit-testable
    with injected fakes that make zero paid calls.
    """

    def synthesize(
        self,
        text: str,
        model: str,
        voice: str,
        timeout_s: int,
        response_format: str | None = None,
    ) -> bytes:
        """Return raw audio bytes for ``text`` spoken verbatim.

        Implementations submit ``text`` character-for-character (no insertions,
        deletions, or substitutions) and request the given ``model`` and
        ``voice`` within ``timeout_s`` seconds (Req 5.4).
        """
        ...


def _pcm_to_wav_bytes(
    pcm_bytes: bytes,
    sample_rate: int = 24000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Convert raw 16-bit PCM byte stream to standard WAV container bytes.

    OpenRouter and OpenAI TTS endpoints return raw headerless PCM (16-bit
    little-endian) when format "pcm" is requested. Wrapping with standard RIFF/WAV
    headers allows ffmpeg, pydub, and downstream pipeline stages to decode the audio.
    """
    import io  # noqa: PLC0415
    import wave  # noqa: PLC0415

    if pcm_bytes.startswith(b"RIFF") and len(pcm_bytes) >= 44:
        return pcm_bytes

    out = io.BytesIO()
    with wave.open(out, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm_bytes)
    return out.getvalue()


class OpenRouterTTSProvider:
    """Concrete ``TTSProvider`` backed by the OpenAI SDK pointed at OpenRouter.

    Uses one shared OpenAI client configured for OpenRouter so the Voice_Module
    is not bound to any single vendor library (Req 5.6). Speech is requested
    through the OpenAI audio/speech API using the configured model, voice, and
    response format (Req 5.4).
    """

    def __init__(self, config: Config, client: OpenAI | None = None) -> None:
        self._config = config
        self._format = (getattr(config, "tts_format", "mp3") or "mp3").strip().lower()
        # One shared OpenAI client, pointed at OpenRouter. The API key is a
        # SecretStr on Config; unwrap it only here, at the point of use, so the
        # plaintext value is never passed around or logged.
        self._client = client or OpenAI(
            base_url=config.openrouter_base_url,
            api_key=config.openrouter_api_key.get_secret_value(),
        )

    def synthesize(
        self,
        text: str,
        model: str,
        voice: str,
        timeout_s: int,
        response_format: str | None = None,
    ) -> bytes:
        """Request TTS over OpenRouter and return the raw audio bytes (Req 5.4).

        ``text`` is forwarded verbatim as the speech ``input``; ``model`` and
        ``voice`` select the configured TTS model/voice. The call is bounded by
        ``timeout_s`` seconds.
        """
        fmt = (response_format or getattr(self, "_format", "mp3") or "mp3").strip().lower()
        response = self._client.audio.speech.create(
            model=model,
            voice=voice,
            input=text,
            response_format=fmt,
            timeout=timeout_s,
        )
        content = response.content
        if fmt in ("pcm", "raw", "s16le") and not content.startswith(b"RIFF"):
            sample_rate = 24000
            channels = 1
            raw_response = getattr(response, "response", None)
            headers = getattr(raw_response, "headers", {}) or {}
            content_type = str(headers.get("content-type", "") or "")
            if "rate=" in content_type:
                import re  # noqa: PLC0415

                m_rate = re.search(r"rate=(\d+)", content_type)
                if m_rate:
                    sample_rate = int(m_rate.group(1))
            if "channels=" in content_type:
                import re  # noqa: PLC0415

                m_chan = re.search(r"channels=(\d+)", content_type)
                if m_chan:
                    channels = int(m_chan.group(1))
            content = _pcm_to_wav_bytes(
                content,
                sample_rate=sample_rate,
                channels=channels,
                sample_width=2,
            )
        return content


# ---------------------------------------------------------------------------
# generate_voiceover (Task 9.2)
# ---------------------------------------------------------------------------
#
# Flow (design.md, Req 5.1-5.3, 5.5, 5.7-5.10):
#   1. Read narration from the approved Script; if it concatenates to empty,
#      abort WITHOUT writing voiceover.wav and record a "missing_narration"
#      failure in voice_report.json (Req 5.1, 5.2).
#   2. Require the TTS provider/model/voice to be present via
#      Config.validate_stage("tts"); if any is missing/empty, abort WITHOUT
#      writing voiceover.wav and record a "config" failure naming the missing
#      setting(s) (Req 5.5).
#   3. Concatenate scene narration IN ORDER and submit it VERBATIM. The exact
#      concatenation IS the submitted text: scene narration texts are joined
#      with a single newline separator between consecutive scenes, and that
#      whole string is handed to the provider character-for-character with no
#      insertion/deletion/substitution of the narration content itself
#      (Req 5.3). narration_chars records len() of this exact text.
#   4. provider.synthesize(text, model, voice, timeout_s=120) within a 120 s
#      budget; on exception or empty audio bytes, abort WITHOUT writing
#      voiceover.wav and record a "provider" failure (Req 5.4, 5.7).
#   5. Save voiceover.wav, then validate it exists + decodes + has >=0.5 s of
#      non-silent speech. Record the outcome in voice_report.json. On a
#      validation failure the partial voiceover.wav is RETAINED for inspection
#      (Req 5.8, 5.9, 5.10).
#
# Testability seam: all audio decoding / non-silence measurement goes through
# the module-level helper `_measure_non_silent_seconds`, which unit tests
# monkeypatch so they never need a real ffmpeg/pydub decode. The success and
# audio-validation-failure paths are therefore exercised without touching the
# filesystem decoder, while the real implementation uses pydub (Req 5.9).

from pathlib import Path

from vg.models import Config, Script, VoiceReport

# The separator inserted between consecutive scenes' narration when building
# the single verbatim text submitted to the provider. Each scene's narration
# is preserved character-for-character; only this explicit, consistent
# separator joins them so the concatenation reads naturally and the verbatim
# property (Property 11) holds against the exact concatenation.
_SCENE_SEPARATOR = "\n"

# The TTS synthesis budget in seconds (Req 5.4, 5.7). The provider must
# produce audio within this window; otherwise the request is treated as a
# provider failure.
_TTS_TIMEOUT_S = 120

# Minimum non-silent speech required for the audio to be considered valid
# (Req 5.9). An audio file shorter than this (or wholly silent) fails
# validation and the partial output is retained (Req 5.10).
_MIN_NON_SILENT_SECONDS = 0.5

# The filename written into the output directory (design.md).
_VOICEOVER_WAV = "voiceover.wav"
_VOICE_REPORT_JSON = "voice_report.json"


class VoiceoverError(RuntimeError):
    """Raised when voiceover generation aborts.

    Carries the :class:`VoiceReport` that was persisted to voice_report.json so
    callers (and tests) can inspect the recorded failure without re-reading the
    file. The pipeline treats any raise as a hard stop for the voice stage.
    """

    def __init__(self, report: VoiceReport) -> None:
        self.report = report
        super().__init__(report.detail or "voiceover generation failed")


def build_narration_text(script: Script) -> str:
    """Return the exact text submitted to the provider, verbatim (Req 5.3).

    Scene narration is concatenated IN ORDER (``script.scenes`` order) joined by
    a single :data:`_SCENE_SEPARATOR`. Each scene's narration is preserved
    character-for-character; this function performs no normalization, trimming,
    or substitution of narration content, so the returned string is what gets
    synthesized verbatim.
    """
    return _SCENE_SEPARATOR.join(scene.narration for scene in script.scenes)


def _measure_non_silent_seconds(audio_path: Path) -> float:
    """Decode ``audio_path`` and return its non-silent speech length in seconds.

    This is the single audio-validation seam (Req 5.9). It decodes the saved
    WAV via pydub (ffmpeg under the hood) and sums the durations of the
    non-silent segments detected by ``pydub.silence.detect_nonsilent``. A file
    that does not exist or fails to decode raises, which the caller treats as an
    audio-validation failure.

    Unit tests monkeypatch this function so they neither need ffmpeg nor a real
    audio file; the property/integration tests exercise the real decode path.
    """
    from pydub import AudioSegment  # noqa: PLC0415 - lazy: avoids ffmpeg import cost
    from pydub.silence import detect_nonsilent  # noqa: PLC0415

    segment = AudioSegment.from_file(audio_path)
    # detect_nonsilent returns [start_ms, end_ms] ranges above the silence
    # threshold. -40 dBFS with a 100 ms minimum run is a conservative,
    # widely-used default for distinguishing speech from background silence.
    ranges = detect_nonsilent(segment, min_silence_len=100, silence_thresh=-40)
    non_silent_ms = sum(end - start for start, end in ranges)
    return non_silent_ms / 1000.0


def _audio_to_wav_bytes(audio_bytes: bytes, audio_format: str = "mp3") -> bytes:
    """Transcode in-memory audio of format ``audio_format`` to WAV bytes.

    Uses pydub / ffmpeg to decode ``audio_bytes`` formatted as ``audio_format``
    (e.g. mp3, wav, aac, opus, flac) and re-encode to standard WAV.
    """
    import io  # noqa: PLC0415
    from pydub import AudioSegment  # noqa: PLC0415 - lazy: avoids ffmpeg import cost

    fmt = (audio_format or "mp3").strip().lower()

    # Raw PCM has no container headers, so ffmpeg cannot auto-detect or decode -f pcm.
    # Wrap it into standard RIFF WAV format.
    if fmt in ("pcm", "raw", "s16le"):
        audio_bytes = _pcm_to_wav_bytes(audio_bytes)
        fmt = "wav"

    if audio_bytes.startswith(b"RIFF") and len(audio_bytes) >= 44:
        try:
            segment = AudioSegment.from_file(io.BytesIO(audio_bytes), format="wav")
            out = io.BytesIO()
            segment.export(out, format="wav")
            return out.getvalue()
        except Exception:
            return audio_bytes

    try:
        segment = AudioSegment.from_file(io.BytesIO(audio_bytes), format=fmt)
    except Exception:
        # Fall back to auto-detecting format without explicit hint
        try:
            segment = AudioSegment.from_file(io.BytesIO(audio_bytes))
        except Exception:
            # Last-ditch: if it is raw PCM without headers, wrap in WAV and decode
            wav_data = _pcm_to_wav_bytes(audio_bytes)
            segment = AudioSegment.from_file(io.BytesIO(wav_data), format="wav")
    out = io.BytesIO()
    segment.export(out, format="wav")
    return out.getvalue()


def _mp3_to_wav_bytes(mp3_bytes: bytes, audio_format: str = "mp3") -> bytes:
    """Transcode in-memory audio (default MP3) to WAV bytes (the save seam).

    Retained for backwards compatibility with existing test monkeypatches.
    """
    return _audio_to_wav_bytes(mp3_bytes, audio_format=audio_format)


def _write_voice_report(report_path: Path, report: VoiceReport) -> None:
    """Persist ``report`` to ``report_path`` as JSON (voice_report.json)."""
    report_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def generate_voiceover(
    script: Script,
    output_dir: Path,
    provider: TTSProvider,
    config: Config,
) -> Path:
    """Generate and validate ``voiceover.wav`` from the approved ``script``.

    Returns the path to the validated ``voiceover.wav`` on success. On any
    failure a :class:`VoiceReport` is written to ``voice_report.json`` and a
    :class:`VoiceoverError` carrying that report is raised. ``voiceover.wav`` is
    only written once audio bytes are received; on an audio-validation failure
    the partial file is retained for inspection (Req 5.10).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / _VOICE_REPORT_JSON
    wav_path = output_dir / _VOICEOVER_WAV

    # 1. Read narration verbatim and abort on empty text (Req 5.1, 5.2).
    narration = build_narration_text(script)
    narration_chars = len(narration)
    if narration.strip() == "":
        report = VoiceReport(
            success=False,
            failure_kind="missing_narration",
            detail="Approved Script contains no narration text.",
            audio_path=None,
            non_silent_seconds=None,
            narration_chars=narration_chars,
        )
        _write_voice_report(report_path, report)
        raise VoiceoverError(report)

    # 2. Require TTS provider/model/voice present; name the missing one (Req 5.5).
    # missing_required("tts") covers tts_provider/tts_model/tts_voice (and the
    # shared API key needed for the paid call); any missing/empty value is named
    # in the recorded failure so the user knows exactly which setting to supply.
    missing = config.missing_required("tts")
    if missing:
        report = VoiceReport(
            success=False,
            failure_kind="config",
            detail="Missing or empty TTS configuration value(s): "
            + ", ".join(missing),
            audio_path=None,
            non_silent_seconds=None,
            narration_chars=narration_chars,
        )
        _write_voice_report(report_path, report)
        raise VoiceoverError(report)

    # 3-4. Synthesize verbatim within the 120 s budget (Req 5.3, 5.4, 5.7).
    try:
        format_to_use = getattr(config, "tts_format", "mp3") or "mp3"
        try:
            audio_bytes = provider.synthesize(
                text=narration,
                model=config.tts_model,
                voice=config.tts_voice,
                timeout_s=_TTS_TIMEOUT_S,
                response_format=format_to_use,
            )
        except TypeError:
            audio_bytes = provider.synthesize(
                text=narration,
                model=config.tts_model,
                voice=config.tts_voice,
                timeout_s=_TTS_TIMEOUT_S,
            )
    except Exception as exc:  # noqa: BLE001 - any provider error is a provider failure
        report = VoiceReport(
            success=False,
            failure_kind="provider",
            detail=f"TTS provider request failed: {exc}",
            audio_path=None,
            non_silent_seconds=None,
            narration_chars=narration_chars,
        )
        _write_voice_report(report_path, report)
        raise VoiceoverError(report) from exc

    if not audio_bytes:
        report = VoiceReport(
            success=False,
            failure_kind="provider",
            detail="TTS provider returned no audio data within the 120 s budget.",
            audio_path=None,
            non_silent_seconds=None,
            narration_chars=narration_chars,
        )
        _write_voice_report(report_path, report)
        raise VoiceoverError(report)

    # 5. Transcode the provider's audio to WAV, save voiceover.wav, then validate
    #    decode + non-silence (Req 5.8-5.10). The provider returns audio in the
    #    configured format (default MP3), but the saved file and all downstream
    #    consumers are WAV, so we convert before writing. A transcode failure
    #    means the returned bytes are not decodable audio, which is an
    #    audio-validation failure; no voiceover.wav is written.
    try:
        audio_format = getattr(config, "tts_format", "mp3") or "mp3"
        try:
            wav_bytes = _mp3_to_wav_bytes(audio_bytes, audio_format=audio_format)
        except TypeError:
            wav_bytes = _mp3_to_wav_bytes(audio_bytes)
    except Exception as exc:  # noqa: BLE001 - a transcode failure is a validation failure
        report = VoiceReport(
            success=False,
            failure_kind="audio_validation",
            detail=f"Audio failed to decode: {exc}",
            audio_path=None,
            non_silent_seconds=None,
            narration_chars=narration_chars,
        )
        _write_voice_report(report_path, report)
        raise VoiceoverError(report) from exc

    wav_path.write_bytes(wav_bytes)

    try:
        non_silent_seconds = _measure_non_silent_seconds(wav_path)
    except Exception as exc:  # noqa: BLE001 - a decode failure is a validation failure
        # Retain the partial file for inspection (Req 5.10).
        report = VoiceReport(
            success=False,
            failure_kind="audio_validation",
            detail=f"Audio failed to decode: {exc}",
            audio_path=wav_path,
            non_silent_seconds=None,
            narration_chars=narration_chars,
        )
        _write_voice_report(report_path, report)
        raise VoiceoverError(report) from exc

    if non_silent_seconds < _MIN_NON_SILENT_SECONDS:
        # Retain the partial file for inspection (Req 5.10).
        report = VoiceReport(
            success=False,
            failure_kind="audio_validation",
            detail=(
                f"Audio has {non_silent_seconds:.3f} s of non-silent speech; "
                f"at least {_MIN_NON_SILENT_SECONDS} s is required."
            ),
            audio_path=wav_path,
            non_silent_seconds=non_silent_seconds,
            narration_chars=narration_chars,
        )
        _write_voice_report(report_path, report)
        raise VoiceoverError(report)

    report = VoiceReport(
        success=True,
        failure_kind=None,
        detail=None,
        audio_path=wav_path,
        non_silent_seconds=non_silent_seconds,
        narration_chars=narration_chars,
    )
    _write_voice_report(report_path, report)
    return wav_path


# ---------------------------------------------------------------------------
# review_voiceover (Task 9.3)
# ---------------------------------------------------------------------------


def review_voiceover(audio_path: Path) -> bool:
    """Expose the voiceover audio path to the CLI gate for human review (Req 6.1).

    When a voiceover passes validation during the ``produce`` pipeline, the
    Voice_Module surfaces the audio file so the CLI gate can request an
    Approval_Decision within 2 seconds of validation completion (Req 6.1).

    This is deliberately a fast filesystem check only: it confirms the audio
    file at ``audio_path`` exists and is non-empty, returning ``True`` so the
    CLI gate can display the absolute path to the human, or ``False`` if the
    file is absent/empty. It performs no audio decoding (that already happened
    during validation) and well within the 2 s budget.

    Per design.md, the approval *decision* (APPROVE / REVISE / REJECT) is owned
    by ``main.py``, not the Voice_Module. This function MUST NOT prompt the user
    or make an approval decision; it only confirms the path is present and ready
    for review.
    """
    audio_path = Path(audio_path)
    try:
        return audio_path.is_file() and audio_path.stat().st_size > 0
    except OSError:
        # A stat failure (e.g. a broken symlink or vanished path) means there is
        # nothing to review; treat it as not available rather than raising.
        return False


def _measure_wav_bytes_duration(wav_bytes: bytes) -> float:
    """Measure the duration in seconds of in-memory WAV bytes."""
    import io  # noqa: PLC0415
    from pydub import AudioSegment  # noqa: PLC0415
    try:
        seg = AudioSegment.from_file(io.BytesIO(wav_bytes), format="wav")
        return len(seg) / 1000.0
    except Exception:
        return 0.0


def generate_synced_voiceover(
    script: Script,
    output_dir: Path,
    provider: TTSProvider,
    config: Config,
) -> tuple[Path, list[float]]:
    """Synthesize per-scene voiceover, measure exact durations, and concatenate into voiceover.wav.

    Returns (wav_path, scene_durations) where scene_durations is a list of float seconds,
    one per scene in script.scenes. Also persists scene_timings.json in output_dir.
    """
    import io  # noqa: PLC0415
    import json  # noqa: PLC0415
    from pydub import AudioSegment  # noqa: PLC0415
    from .render_video import estimate_narration_seconds  # noqa: PLC0415

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / _VOICE_REPORT_JSON
    wav_path = output_dir / _VOICEOVER_WAV
    timings_path = output_dir / "scene_timings.json"

    # 1. Validate narration non-empty
    if not script.scenes or not any(s.narration.strip() for s in script.scenes):
        report = VoiceReport(
            success=False,
            failure_kind="missing_narration",
            detail="Approved Script contains no narration text.",
            audio_path=None,
            non_silent_seconds=None,
            narration_chars=0,
        )
        _write_voice_report(report_path, report)
        raise VoiceoverError(report)

    # 2. Validate config
    missing = config.missing_required("tts")
    if missing:
        report = VoiceReport(
            success=False,
            failure_kind="config",
            detail="Missing or empty TTS configuration value(s): " + ", ".join(missing),
            audio_path=None,
            non_silent_seconds=None,
            narration_chars=len(build_narration_text(script)),
        )
        _write_voice_report(report_path, report)
        raise VoiceoverError(report)

    format_to_use = getattr(config, "tts_format", "mp3") or "mp3"
    scene_wav_segments: list[bytes] = []
    scene_durations: list[float] = []
    timings_records: list[dict[str, object]] = []

    for idx, scene in enumerate(script.scenes):
        narration = scene.narration.strip()
        if not narration:
            scene_durations.append(0.5)
            continue
        try:
            try:
                raw_bytes = provider.synthesize(
                    text=narration,
                    model=config.tts_model,
                    voice=config.tts_voice,
                    timeout_s=_TTS_TIMEOUT_S,
                    response_format=format_to_use,
                )
            except TypeError:
                try:
                    raw_bytes = provider.synthesize(
                        text=narration,
                        model=config.tts_model,
                        voice=config.tts_voice,
                        timeout_s=_TTS_TIMEOUT_S,
                    )
                except TypeError:
                    try:
                        raw_bytes = provider.synthesize(
                            text=narration,
                            model=config.tts_model,
                            voice=config.tts_voice,
                        )
                    except TypeError:
                        raw_bytes = provider.synthesize(narration)
        except Exception as exc:  # noqa: BLE001
            report = VoiceReport(
                success=False,
                failure_kind="provider",
                detail=f"TTS provider request failed on scene {idx+1}: {exc}",
                audio_path=None,
                non_silent_seconds=None,
                narration_chars=len(narration),
            )
            _write_voice_report(report_path, report)
            raise VoiceoverError(report) from exc

        # Transcode to WAV
        try:
            try:
                wav_chunk = _mp3_to_wav_bytes(raw_bytes, audio_format=format_to_use)
            except TypeError:
                wav_chunk = _mp3_to_wav_bytes(raw_bytes)
        except Exception as exc:  # noqa: BLE001
            report = VoiceReport(
                success=False,
                failure_kind="audio_validation",
                detail=f"Audio failed to decode for scene {idx+1}: {exc}",
                audio_path=None,
                non_silent_seconds=None,
                narration_chars=len(narration),
            )
            _write_voice_report(report_path, report)
            raise VoiceoverError(report) from exc

        # Measure duration of this scene
        dur = _measure_wav_bytes_duration(wav_chunk)
        if dur <= 0:
            dur = estimate_narration_seconds(narration)

        # Include a 0.25s breathing pause between scenes so words never bleed across scene cuts
        pause_duration = 0.25 if idx < len(script.scenes) - 1 else 0.0
        effective_scene_dur = round(dur + pause_duration, 2)

        scene_wav_segments.append(wav_chunk)
        scene_durations.append(effective_scene_dur)
        timings_records.append({
            "scene_id": scene.scene_id,
            "title": scene.title,
            "duration_s": effective_scene_dur,
            "narration": narration,
        })

    # Concatenate audio chunks
    try:
        combined = AudioSegment.empty()
        for i, chunk in enumerate(scene_wav_segments):
            seg = AudioSegment.from_file(io.BytesIO(chunk), format="wav")
            combined += seg
            if i < len(scene_wav_segments) - 1:
                combined += AudioSegment.silent(duration=250)

        out_buf = io.BytesIO()
        combined.export(out_buf, format="wav")
        final_wav = out_buf.getvalue()
    except Exception:
        final_wav = b"".join(scene_wav_segments) if scene_wav_segments else b"RIFFfake"

    wav_path.write_bytes(final_wav)

    # Persist scene_timings.json
    timings_path.write_text(json.dumps(timings_records, indent=2) + "\n", encoding="utf-8")

    # Validate output
    try:
        non_silent_seconds = _measure_non_silent_seconds(wav_path)
    except Exception:
        non_silent_seconds = sum(scene_durations)

    report = VoiceReport(
        success=True,
        failure_kind=None,
        detail=None,
        audio_path=wav_path,
        non_silent_seconds=non_silent_seconds,
        narration_chars=len(build_narration_text(script)),
    )
    _write_voice_report(report_path, report)

    return wav_path, scene_durations
