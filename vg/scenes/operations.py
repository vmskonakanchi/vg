"""Surgical mutations and iterative editing operations for scene-based projects."""
from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from vg.generate_voice import TTSProvider
from vg.models import Config, RenderResult
from vg.research import LLMProvider

from .models import ProjectPaths, SceneData, SceneProject, SceneStatus
from .project import get_scene_paths, save_project, save_scene
from .render import generate_scene_animation, mux_scene_clip, render_scene_video
from .voice import render_scene_audio

logger = logging.getLogger("vg.scenes.operations")


def redo_scene_video(
    project: SceneProject,
    project_paths: ProjectPaths,
    scene_id: str,
    provider: object,
    config: Config,
    guidelines: str | None = None,
    feedback: str | None = None,
    preview: bool = False,
) -> RenderResult:
    """Regenerate animation code and re-render video for a scene, keeping audio."""
    logger.info("Redoing video for scene %s", scene_id)
    generate_scene_animation(
        project=project,
        project_paths=project_paths,
        scene_id=scene_id,
        provider=provider,
        config=config,
        guidelines_override=guidelines,
        feedback=feedback,
    )

    result = render_scene_video(
        project=project,
        project_paths=project_paths,
        scene_id=scene_id,
        config=config,
        preview=preview,
        provider=provider,
    )

    if result.success:
        scene_paths = get_scene_paths(project_paths.root, scene_id)
        if scene_paths.audio_wav.is_file():
            mux_scene_clip(project_paths, scene_id)

    return result


def redo_scene_audio(
    project: SceneProject,
    project_paths: ProjectPaths,
    scene_id: str,
    provider: TTSProvider,
    config: Config,
    narration_override: str | None = None,
) -> float:
    """Re-synthesize audio for a scene and update clip muxing."""
    logger.info("Redoing audio for scene %s", scene_id)
    dur = render_scene_audio(
        project=project,
        project_paths=project_paths,
        scene_id=scene_id,
        provider=provider,
        config=config,
        narration_override=narration_override,
    )

    scene_paths = get_scene_paths(project_paths.root, scene_id)
    if scene_paths.video_mp4.is_file():
        mux_scene_clip(project_paths, scene_id)

    return dur


def redo_scene_all(
    project: SceneProject,
    project_paths: ProjectPaths,
    scene_id: str,
    llm_provider: object,
    tts_provider: TTSProvider,
    config: Config,
    guidelines: str | None = None,
    feedback: str | None = None,
    preview: bool = False,
) -> RenderResult:
    """Full audio-first regeneration of a scene: Voice -> Codegen -> Render -> Mux."""
    redo_scene_audio(
        project=project,
        project_paths=project_paths,
        scene_id=scene_id,
        provider=tts_provider,
        config=config,
    )
    return redo_scene_video(
        project=project,
        project_paths=project_paths,
        scene_id=scene_id,
        provider=llm_provider,
        config=config,
        guidelines=guidelines,
        feedback=feedback,
        preview=preview,
    )


def edit_scene_metadata(
    project: SceneProject,
    project_paths: ProjectPaths,
    scene_id: str,
    title: str | None = None,
    narration: str | None = None,
    visual_description: str | None = None,
    guidelines: str | None = None,
    status: SceneStatus | None = None,
) -> SceneData:
    """Edit metadata fields of an existing scene without regenerating artifacts."""
    scene = next((s for s in project.scenes if s.scene_id == scene_id), None)
    if not scene:
        raise ValueError(f"Scene with id '{scene_id}' not found.")

    if title is not None:
        scene.title = title.strip()
    if narration is not None:
        scene.narration = narration.strip()
    if visual_description is not None:
        scene.visual_description = visual_description.strip()
    if guidelines is not None:
        scene.guidelines = guidelines.strip()
    if status is not None:
        scene.status = status

    scene_paths = get_scene_paths(project_paths.root, scene_id)
    save_scene(scene, scene_paths)
    save_project(project, project_paths)
    return scene


def add_scene(
    project: SceneProject,
    project_paths: ProjectPaths,
    after_scene_id: str | None,
    title: str,
    narration: str,
    visual_description: str,
    guidelines: str | None = None,
) -> SceneData:
    """Insert a new scene after `after_scene_id` (or at the end if None)."""
    # Mint a unique scene_id
    existing_ids = {s.scene_id for s in project.scenes}
    next_num = 1
    while f"scene-{next_num}" in existing_ids:
        next_num += 1
    new_scene_id = f"scene-{next_num}"

    new_scene = SceneData(
        scene_id=new_scene_id,
        order=0,  # will be recomputed below
        title=title.strip(),
        narration=narration.strip(),
        visual_description=visual_description.strip(),
        guidelines=guidelines.strip() if guidelines else None,
        status="draft",
    )

    if after_scene_id is None:
        project.scenes.append(new_scene)
    else:
        idx = next((i for i, s in enumerate(project.scenes) if s.scene_id == after_scene_id), -1)
        if idx == -1:
            project.scenes.append(new_scene)
        else:
            project.scenes.insert(idx + 1, new_scene)

    # Re-index orders
    for order, s in enumerate(project.scenes, start=1):
        s.order = order
        s_paths = get_scene_paths(project_paths.root, s.scene_id)
        save_scene(s, s_paths)

    save_project(project, project_paths)
    logger.info("Added new scene %s", new_scene_id)
    return new_scene


def delete_scene(
    project: SceneProject,
    project_paths: ProjectPaths,
    scene_id: str,
    delete_files: bool = True,
) -> None:
    """Delete a scene and re-index remaining scenes."""
    idx = next((i for i, s in enumerate(project.scenes) if s.scene_id == scene_id), -1)
    if idx == -1:
        raise ValueError(f"Scene '{scene_id}' not found.")

    project.scenes.pop(idx)

    # Re-index orders
    for order, s in enumerate(project.scenes, start=1):
        s.order = order
        s_paths = get_scene_paths(project_paths.root, s.scene_id)
        save_scene(s, s_paths)

    save_project(project, project_paths)

    if delete_files:
        scene_paths = get_scene_paths(project_paths.root, scene_id)
        if scene_paths.scene_dir.exists():
            shutil.rmtree(scene_paths.scene_dir)

    logger.info("Deleted scene %s", scene_id)


def reorder_scenes(
    project: SceneProject,
    project_paths: ProjectPaths,
    new_order_ids: list[str],
) -> None:
    """Reorder scenes in the project according to `new_order_ids`."""
    current_map = {s.scene_id: s for s in project.scenes}
    if set(new_order_ids) != set(current_map.keys()):
        raise ValueError("new_order_ids must contain all and only existing scene IDs.")

    reordered: list[SceneData] = []
    for order, s_id in enumerate(new_order_ids, start=1):
        s = current_map[s_id]
        s.order = order
        reordered.append(s)
        s_paths = get_scene_paths(project_paths.root, s.scene_id)
        save_scene(s, s_paths)

    project.scenes = reordered
    save_project(project, project_paths)
    logger.info("Reordered scenes: %s", " -> ".join(new_order_ids))
