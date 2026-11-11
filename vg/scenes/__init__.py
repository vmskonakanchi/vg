"""Scene-based production engine for VG."""
from .assemble import assemble_project
from .models import ProjectPaths, SceneData, ScenePaths, SceneProject, SceneStatus
from .operations import (
    add_scene,
    delete_scene,
    edit_scene_metadata,
    redo_scene_all,
    redo_scene_audio,
    redo_scene_video,
    reorder_scenes,
)
from .project import (
    get_project_paths,
    get_scene_paths,
    init_project,
    load_project,
    mint_job_id,
    save_project,
    save_scene,
)
from .render import (
    generate_scene_animation,
    mux_scene_clip,
    render_scene_video,
)
from .storyboard import generate_storyboard
from .voice import render_scene_audio

__all__ = [
    "SceneProject",
    "SceneData",
    "SceneStatus",
    "ScenePaths",
    "ProjectPaths",
    "init_project",
    "load_project",
    "save_project",
    "save_scene",
    "get_project_paths",
    "get_scene_paths",
    "mint_job_id",
    "generate_storyboard",
    "render_scene_audio",
    "generate_scene_animation",
    "render_scene_video",
    "mux_scene_clip",
    "assemble_project",
    "redo_scene_audio",
    "redo_scene_video",
    "redo_scene_all",
    "edit_scene_metadata",
    "add_scene",
    "delete_scene",
    "reorder_scenes",
]
