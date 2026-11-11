"""Single-scene animation code generation, sandboxed rendering, and clip muxing."""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from vg.models import Config, RenderResult
from vg.render_video import (
    EXPECTED_MANIM_VERSION,
    _NO_LATEX_CONSTRAINT,
    _STICK_FIGURE_DOCS,
    _call_create,
    check_manim_version,
    introspect_manim_api,
    latex_available,
    test_and_render,
)

from .models import ProjectPaths, SceneData, SceneProject
from .project import get_scene_paths, save_project, save_scene

logger = logging.getLogger("vg.scenes.render")


def _clean_python_code(raw: str) -> str:
    """Strip markdown code block fences if emitted by the LLM."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return text.strip()


def build_single_scene_prompt(
    scene: SceneData,
    project: SceneProject,
    api_surface: frozenset[str],
    guidelines_override: str | None = None,
    feedback: str | None = None,
) -> str:
    """Build a targeted Manim prompt for a single scene with continuity context."""
    api_list = ", ".join(sorted(api_surface))
    lines: list[str] = [
        f"You generate a single self-contained Manim (Community v{EXPECTED_MANIM_VERSION}) Python "
        f"scene file for Scene {scene.order}: '{scene.title}'.\n",
        "HARD CONSTRAINTS:\n",
        "1. Output ONLY valid Python source for this scene file - no markdown commentary.\n",
        "2. Define exactly ONE manim Scene class: `class SceneAnimation(Scene):`.\n",
        "3. Import manim at the top with: `from manim import *`.\n",
        "4. DO NOT render citations, bibliographic references, or URLs anywhere on screen.\n",
    ]

    if not latex_available():
        lines.append(_NO_LATEX_CONSTRAINT)

    # Audio-first duration pacing
    if scene.duration_s is not None and scene.duration_s > 0:
        lines.append(
            f"\n=== EXACT SCENE DURATION CONSTRAINT (CRITICAL) ===\n"
            f"Voiceover narration has been recorded for this scene at EXACTLY {scene.duration_s:.2f} seconds.\n"
            f"You MUST pace your animations and holds so that the total scene duration (sum of run_time "
            f"and self.wait(...) calls) EQUALS EXACTLY {scene.duration_s:.2f} seconds.\n"
            f"Hold the final frame with self.wait(...) to fill remaining time if necessary."
        )
    else:
        lines.append(
            "\n=== SCENE DURATION CONSTRAINT ===\n"
            "Target on-screen duration: ~15 to 20 seconds. Pace run_time and self.wait(...) accordingly."
        )

    # Guidelines
    effective_guidelines = guidelines_override or scene.guidelines or project.global_guidelines
    if effective_guidelines:
        lines.append(f"\n=== VISUAL & STYLING GUIDELINES ===\n{effective_guidelines}")

    # Revision Feedback
    if feedback:
        lines.append(
            f"\n=== REVISION FEEDBACK FROM REVIEW ===\n{feedback}\n"
            "Modify the animation code to directly address this feedback."
        )

    # Narrative Continuity
    scenes_sorted = sorted(project.scenes, key=lambda s: s.order)
    current_idx = next((i for i, s in enumerate(scenes_sorted) if s.scene_id == scene.scene_id), -1)
    if current_idx > 0:
        prev = scenes_sorted[current_idx - 1]
        lines.append(f"\n=== PREVIOUS SCENE CONTEXT ===\nPrevious Scene ({prev.title}): {prev.visual_description}")
    if current_idx >= 0 and current_idx < len(scenes_sorted) - 1:
        nxt = scenes_sorted[current_idx + 1]
        lines.append(f"\n=== NEXT SCENE CONTEXT ===\nNext Scene ({nxt.title}): {nxt.visual_description}")

    # Scene Content
    lines.append(f"\n=== SCENE CONTENT TO ANIMATE ===")
    lines.append(f"Title: {scene.title}")
    lines.append(f"Spoken Narration (for timing & pacing only): {scene.narration}")
    lines.append(f"Visual Description (What to display): {scene.visual_description}")
    if scene.technical_claims:
        lines.append("Key Claims to Depict:")
        for claim in scene.technical_claims:
            lines.append(f"  - {claim}")

    # API Surface & Extensions
    lines.append("\n=== INSTALLED MANIM API SURFACE (only these symbols exist) ===")
    lines.append(api_list)
    lines.append(_STICK_FIGURE_DOCS)

    lines.append(
        "\nGenerate the Python Manim code now. Define `class SceneAnimation(Scene): def construct(self): ...`."
    )
    return "\n".join(lines)


def generate_scene_animation(
    project: SceneProject,
    project_paths: ProjectPaths,
    scene_id: str,
    provider: object,
    config: Config,
    guidelines_override: str | None = None,
    feedback: str | None = None,
    generator_fn: Callable[[str], str] | None = None,
) -> Path:
    """Generate animation.py for a single scene and write it to its scene directory."""
    check_manim_version()
    scene = next((s for s in project.scenes if s.scene_id == scene_id), None)
    if not scene:
        raise ValueError(f"Scene with id '{scene_id}' not found in project.")

    scene_paths = get_scene_paths(project_paths.root, scene_id)
    scene_paths.scene_dir.mkdir(parents=True, exist_ok=True)

    api_surface = introspect_manim_api()
    prompt = build_single_scene_prompt(
        scene=scene,
        project=project,
        api_surface=api_surface,
        guidelines_override=guidelines_override,
        feedback=feedback,
    )

    if generator_fn is not None:
        raw_code = generator_fn(prompt)
    else:
        create = getattr(provider, "_create", None)
        if not callable(create):
            raise RuntimeError("Provider does not support code generation.")
        completion = _call_create(create, prompt, config)
        from vg.research import _get, _message_of
        msg = _message_of(completion)
        raw_code = _get(msg, "content", None) or ""

    clean_code = _clean_python_code(raw_code)
    if not clean_code:
        raise RuntimeError(f"Code generator returned empty source for scene {scene_id}.")

    scene_paths.animation_py.write_text(clean_code + "\n", encoding="utf-8")
    if guidelines_override:
        scene.guidelines = guidelines_override
        scene_paths.guidelines_txt.write_text(guidelines_override, encoding="utf-8")
        save_scene(scene, scene_paths)
        save_project(project, project_paths)

    logger.info("Generated animation.py for scene %s (%d chars)", scene_id, len(clean_code))
    return scene_paths.animation_py


def render_scene_video(
    project: SceneProject,
    project_paths: ProjectPaths,
    scene_id: str,
    config: Config,
    preview: bool = False,
    provider: object | None = None,
) -> RenderResult:
    """Render a single scene's animation.py into video.mp4 with repair loop."""
    scene = next((s for s in project.scenes if s.scene_id == scene_id), None)
    if not scene:
        raise ValueError(f"Scene with id '{scene_id}' not found in project.")

    scene_paths = get_scene_paths(project_paths.root, scene_id)
    if not scene_paths.animation_py.is_file():
        raise FileNotFoundError(f"No animation.py found for scene {scene_id} at {scene_paths.animation_py}")

    scene.status = "rendering"
    save_scene(scene, scene_paths)
    save_project(project, project_paths)

    effective_guidelines = scene.guidelines or project.global_guidelines

    render_result = test_and_render(
        animation_path=scene_paths.animation_py,
        output_dir=scene_paths.scene_dir,
        config=config,
        preview=preview,
        provider=provider,
        expected_duration_s=scene.duration_s,
        guidelines=effective_guidelines,
    )

    if render_result.success:
        # Standardize silent video path to video.mp4
        silent_video = scene_paths.scene_dir / "video_silent.mp4"
        if silent_video.is_file():
            shutil.copy2(silent_video, scene_paths.video_mp4)

        scene.status = "ready"
        scene.error_detail = None
    else:
        scene.status = "error"
        scene.error_detail = f"Render failed ({render_result.failed_phase}): {render_result.error_detail}"

    save_scene(scene, scene_paths)
    save_project(project, project_paths)
    return render_result


def mux_scene_clip(
    project_paths: ProjectPaths,
    scene_id: str,
) -> Path:
    """Mux video.mp4 and audio.wav into clip.mp4 for standalone preview."""
    scene_paths = get_scene_paths(project_paths.root, scene_id)
    if not scene_paths.video_mp4.is_file():
        raise FileNotFoundError(f"Video file missing for scene {scene_id}: {scene_paths.video_mp4}")
    if not scene_paths.audio_wav.is_file():
        raise FileNotFoundError(f"Audio file missing for scene {scene_id}: {scene_paths.audio_wav}")

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(scene_paths.video_mp4),
        "-i", str(scene_paths.audio_wav),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        str(scene_paths.clip_mp4),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg muxing failed for scene {scene_id}: {result.stderr}")

    logger.info("Muxed clip.mp4 for scene %s", scene_id)
    return scene_paths.clip_mp4
