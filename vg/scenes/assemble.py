"""Assembly module for stitching scene clips into the final video."""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from vg.core_utils import check_ffmpeg_available, validate_final

from .models import ProjectPaths, SceneProject
from .project import get_scene_paths, save_project
from .render import mux_scene_clip

logger = logging.getLogger("vg.scenes.assemble")


def assemble_project(
    project: SceneProject,
    project_paths: ProjectPaths,
    only_approved: bool = False,
) -> Path:
    """Concatenate rendered scene clips in order into final.mp4."""
    if not check_ffmpeg_available():
        raise RuntimeError("FFmpeg is not available on PATH.")

    scenes_sorted = sorted(project.scenes, key=lambda s: s.order)
    if only_approved:
        scenes_to_assemble = [s for s in scenes_sorted if s.status == "approved"]
    else:
        scenes_to_assemble = scenes_sorted

    if not scenes_to_assemble:
        raise ValueError("No scenes available to assemble.")

    # Ensure all scenes have a valid clip.mp4
    clip_paths: list[Path] = []
    for scene in scenes_to_assemble:
        s_paths = get_scene_paths(project_paths.root, scene.scene_id)
        if not s_paths.clip_mp4.is_file():
            if s_paths.video_mp4.is_file() and s_paths.audio_wav.is_file():
                mux_scene_clip(project_paths, scene.scene_id)
            else:
                raise FileNotFoundError(
                    f"Scene {scene.scene_id} is missing rendered clip.mp4 (or video/audio sources)."
                )
        clip_paths.append(s_paths.clip_mp4)

    logger.info("Assembling %d scene clips into final.mp4", len(clip_paths))

    # Write concat manifest
    manifest_path = project_paths.root / "concat_manifest.txt"
    lines = [f"file '{clip.resolve()}'" for clip in clip_paths]
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Fast stream-copy concat
    cmd_copy = [
        "ffmpeg",
        "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(manifest_path),
        "-c", "copy",
        str(project_paths.final_mp4),
    ]

    res = subprocess.run(cmd_copy, capture_output=True, text=True)
    if res.returncode != 0:
        logger.warning("Stream copy concat failed (%s); falling back to re-encoding concat.", res.stderr)
        # Fallback to re-encode concat
        cmd_reencode = [
            "ffmpeg",
            "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(manifest_path),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            str(project_paths.final_mp4),
        ]
        res_reencode = subprocess.run(cmd_reencode, capture_output=True, text=True)
        if res_reencode.returncode != 0:
            raise RuntimeError(f"FFmpeg assembly failed: {res_reencode.stderr}")

    # Validate output
    val = validate_final(project_paths.final_mp4)
    if not val.success:
        raise RuntimeError(f"Final video validation failed: {val.detail}")

    project.status = "assembled"
    save_project(project, project_paths)
    logger.info("Assembled final.mp4 successfully at %s", project_paths.final_mp4)
    return project_paths.final_mp4
