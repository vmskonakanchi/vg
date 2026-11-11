"""Data models for the scene-based production workflow."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SceneStatus = Literal["draft", "rendering", "ready", "error", "approved"]


class SceneData(BaseModel):
    """Data representation of a single production scene."""
    model_config = ConfigDict(extra="ignore")

    scene_id: str
    order: int
    title: str
    narration: str
    visual_description: str
    technical_claims: list[str] = Field(default_factory=list)
    guidelines: str | None = None
    duration_s: float | None = None
    status: SceneStatus = "draft"
    error_detail: str | None = None


class SceneProject(BaseModel):
    """Top-level project representation tracking all scenes and global metadata."""
    model_config = ConfigDict(extra="ignore")

    job_id: str
    topic: str
    global_guidelines: str | None = None
    status: str = "draft"
    created_at: str
    updated_at: str
    scenes: list[SceneData] = Field(default_factory=list)


@dataclass
class ScenePaths:
    """Filesystem paths for artifacts belonging to a single scene."""
    scene_dir: Path
    scene_json: Path
    audio_wav: Path
    animation_py: Path
    video_mp4: Path
    clip_mp4: Path
    render_report: Path
    guidelines_txt: Path


@dataclass
class ProjectPaths:
    """Filesystem paths for a scene-based project."""
    root: Path
    project_json: Path
    research_md: Path
    sources_json: Path
    final_mp4: Path
    scenes_dir: Path
