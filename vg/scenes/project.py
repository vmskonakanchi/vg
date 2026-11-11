"""Project lifecycle and filesystem management for scene-based projects."""
from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from .models import ProjectPaths, SceneData, ScenePaths, SceneProject

_MAX_SLUG_LEN = 60
_FALLBACK_SLUG = "topic"


def _slugify(topic: str) -> str:
    """Return a filesystem-safe, lowercase slug for a topic."""
    normalized = unicodedata.normalize("NFKD", topic)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^A-Za-z0-9]+", "-", ascii_text).strip("-").lower()
    slug = slug[:_MAX_SLUG_LEN].strip("-")
    return slug or _FALLBACK_SLUG


def mint_job_id(topic: str) -> str:
    """Mint a unique, readable Job_Id with UTC timestamp and topic slug."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{_slugify(topic)}"


def get_project_paths(base_dir: Path, job_id: str) -> ProjectPaths:
    """Resolve filesystem paths for a scene-based project."""
    root = (base_dir / job_id).resolve()
    return ProjectPaths(
        root=root,
        project_json=root / "project.json",
        research_md=root / "research.md",
        sources_json=root / "sources.json",
        final_mp4=root / "final.mp4",
        scenes_dir=root / "scenes",
    )


def get_scene_paths(project_root: Path, scene_id: str) -> ScenePaths:
    """Resolve filesystem paths for a specific scene's directory and artifacts."""
    scene_dir = (project_root / "scenes" / scene_id).resolve()
    return ScenePaths(
        scene_dir=scene_dir,
        scene_json=scene_dir / "scene.json",
        audio_wav=scene_dir / "audio.wav",
        animation_py=scene_dir / "animation.py",
        video_mp4=scene_dir / "video.mp4",
        clip_mp4=scene_dir / "clip.mp4",
        render_report=scene_dir / "render_report.json",
        guidelines_txt=scene_dir / "guidelines.txt",
    )


def init_project(
    topic: str,
    global_guidelines: str | None = None,
    base_dir: Path = Path("artifacts"),
    job_id: str | None = None,
) -> tuple[SceneProject, ProjectPaths]:
    """Initialize a new scene project on disk."""
    effective_job_id = job_id or mint_job_id(topic)
    paths = get_project_paths(base_dir, effective_job_id)

    paths.root.mkdir(parents=True, exist_ok=True)
    paths.scenes_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc).isoformat()
    project = SceneProject(
        job_id=effective_job_id,
        topic=topic.strip(),
        global_guidelines=global_guidelines.strip() if global_guidelines else None,
        status="draft",
        created_at=now,
        updated_at=now,
        scenes=[],
    )

    save_project(project, paths)
    return project, paths


def load_project(project_dir: Path) -> tuple[SceneProject, ProjectPaths]:
    """Load an existing scene project from disk."""
    project_dir = project_dir.resolve()
    paths = ProjectPaths(
        root=project_dir,
        project_json=project_dir / "project.json",
        research_md=project_dir / "research.md",
        sources_json=project_dir / "sources.json",
        final_mp4=project_dir / "final.mp4",
        scenes_dir=project_dir / "scenes",
    )
    if not paths.project_json.is_file():
        raise FileNotFoundError(f"Project state file not found at {paths.project_json}")

    raw = paths.project_json.read_text(encoding="utf-8")
    data = json.loads(raw)
    project = SceneProject.model_validate(data)
    return project, paths


def save_project(project: SceneProject, paths: ProjectPaths) -> None:
    """Save project metadata and scene list to project.json."""
    project.updated_at = datetime.now(timezone.utc).isoformat()
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.project_json.write_text(
        project.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )


def save_scene(scene: SceneData, scene_paths: ScenePaths) -> None:
    """Save individual scene data to its scene.json."""
    scene_paths.scene_dir.mkdir(parents=True, exist_ok=True)
    scene_paths.scene_json.write_text(
        scene.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    if scene.guidelines:
        scene_paths.guidelines_txt.write_text(scene.guidelines, encoding="utf-8")
