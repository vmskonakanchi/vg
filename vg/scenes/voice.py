"""Single-scene voiceover synthesis module.

Synthesizes audio for an individual scene, measures its duration accurately,
and updates scene state.
"""
from __future__ import annotations

import logging
from pathlib import Path

from vg.generate_voice import (
    TTSProvider,
    _measure_non_silent_seconds,
    _measure_wav_bytes_duration,
    _mp3_to_wav_bytes,
)
from vg.models import Config

from .models import ProjectPaths, SceneData, SceneProject
from .project import get_scene_paths, save_project, save_scene

logger = logging.getLogger("vg.scenes.voice")


def render_scene_audio(
    project: SceneProject,
    project_paths: ProjectPaths,
    scene_id: str,
    provider: TTSProvider,
    config: Config,
    narration_override: str | None = None,
) -> float:
    """Synthesize voiceover for a single scene and measure its duration."""
    scene = next((s for s in project.scenes if s.scene_id == scene_id), None)
    if not scene:
        raise ValueError(f"Scene with id '{scene_id}' not found in project.")

    if narration_override is not None:
        scene.narration = narration_override.strip()

    narration = scene.narration.strip()
    if not narration:
        raise ValueError(f"Scene '{scene_id}' has empty narration text.")

    # Validate TTS config
    missing = config.missing_required("tts")
    if missing:
        raise ValueError(f"Missing required TTS config: {', '.join(missing)}")

    format_to_use = getattr(config, "tts_format", "mp3") or "mp3"
    logger.info("Synthesizing voiceover for scene %s (%d chars)", scene_id, len(narration))

    # Synthesize audio bytes
    try:
        try:
            raw_bytes = provider.synthesize(
                text=narration,
                model=config.tts_model,
                voice=config.tts_voice,
                timeout_s=120,
                response_format=format_to_use,
            )
        except TypeError:
            raw_bytes = provider.synthesize(
                text=narration,
                model=config.tts_model,
                voice=config.tts_voice,
                timeout_s=120,
            )
    except Exception as exc:
        scene.status = "error"
        scene.error_detail = f"TTS synthesis failed: {exc}"
        scene_paths = get_scene_paths(project_paths.root, scene_id)
        save_scene(scene, scene_paths)
        save_project(project, project_paths)
        raise RuntimeError(f"TTS synthesis failed for scene {scene_id}: {exc}") from exc

    if not raw_bytes:
        raise RuntimeError(f"TTS provider returned empty audio for scene {scene_id}.")

    # Transcode to WAV
    try:
        wav_bytes = _mp3_to_wav_bytes(raw_bytes, audio_format=format_to_use)
    except TypeError:
        wav_bytes = _mp3_to_wav_bytes(raw_bytes)

    scene_paths = get_scene_paths(project_paths.root, scene_id)
    scene_paths.audio_wav.write_bytes(wav_bytes)

    # Measure duration
    dur = _measure_wav_bytes_duration(wav_bytes)
    if dur <= 0:
        # Fallback to non-silent seconds or estimate
        try:
            dur = _measure_non_silent_seconds(scene_paths.audio_wav)
        except Exception:
            from vg.render_video import estimate_narration_seconds
            dur = estimate_narration_seconds(narration)

    # Add 0.3s breathing buffer to ensure clean endings
    effective_dur = round(dur + 0.3, 2)
    scene.duration_s = effective_dur
    scene.error_detail = None

    save_scene(scene, scene_paths)
    save_project(project, project_paths)
    logger.info("Scene %s audio rendered: %.2fs", scene_id, effective_dur)
    return effective_dur
