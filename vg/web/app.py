"""FastAPI application for the VG scene-based production webapp."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from vg.core_utils import load_config
from vg.generate_voice import OpenRouterTTSProvider
from vg.research import OpenRouterLLMProvider
from vg.scenes import (
    add_scene,
    assemble_project,
    delete_scene,
    edit_scene_metadata,
    generate_storyboard,
    get_project_paths,
    get_scene_paths,
    init_project,
    load_project,
    mux_scene_clip,
    redo_scene_all,
    redo_scene_audio,
    redo_scene_video,
    reorder_scenes,
)

BASE_DIR = Path(__file__).parent
TEMPLATES_DIR = BASE_DIR / "templates"

app = FastAPI(title="VG — Scene Video Studio")

# Load configuration and initialize providers
config = load_config()
artifacts_dir = config.output_dir.resolve()
artifacts_dir.mkdir(parents=True, exist_ok=True)

# Mount artifacts folder to serve video/audio directly
app.mount("/media", StaticFiles(directory=str(artifacts_dir)), name="media")

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Lazy-loaded providers
_llm_provider: OpenRouterLLMProvider | None = None
_tts_provider: OpenRouterTTSProvider | None = None


def get_llm() -> OpenRouterLLMProvider:
    global _llm_provider
    if _llm_provider is None:
        _llm_provider = OpenRouterLLMProvider(config)
    return _llm_provider


def get_tts() -> OpenRouterTTSProvider:
    global _tts_provider
    if _tts_provider is None:
        _tts_provider = OpenRouterTTSProvider(config)
    return _tts_provider


def list_projects() -> list[dict[str, Any]]:
    """Scan artifacts directory for valid scene-based projects."""
    projects = []
    if not artifacts_dir.exists():
        return projects

    for folder in sorted(artifacts_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if folder.is_dir() and (folder / "project.json").is_file():
            try:
                proj, _ = load_project(folder)
                projects.append({
                    "job_id": proj.job_id,
                    "topic": proj.topic,
                    "status": proj.status,
                    "scene_count": len(proj.scenes),
                    "created_at": proj.created_at,
                    "has_final": (folder / "final.mp4").is_file(),
                })
            except Exception:
                continue
    return projects


# ============================================================================
# Page Routes
# ============================================================================

@app.get("/", response_class=HTMLResponse)
async def index_page(request: Request):
    """Dashboard listing all projects with a new project modal."""
    projects = list_projects()
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"projects": projects},
    )


@app.get("/project/{job_id}", response_class=HTMLResponse)
async def project_page(request: Request, job_id: str):
    """Main scene editor and studio workspace for a project."""
    project_dir = artifacts_dir / job_id
    if not project_dir.is_dir():
        raise HTTPException(status_code=404, detail="Project not found")

    project, paths = load_project(project_dir)
    scenes_sorted = sorted(project.scenes, key=lambda s: s.order)
    selected_scene = scenes_sorted[0] if scenes_sorted else None
    has_final = paths.final_mp4.is_file()

    has_video = False
    has_audio = False
    has_clip = False
    animation_code = None
    if selected_scene:
        s_paths = get_scene_paths(paths.root, selected_scene.scene_id)
        has_video = s_paths.video_mp4.is_file()
        has_audio = s_paths.audio_wav.is_file()
        has_clip = s_paths.clip_mp4.is_file()
        if s_paths.animation_py.is_file():
            try:
                animation_code = s_paths.animation_py.read_text(encoding="utf-8")
            except Exception:
                pass

    return templates.TemplateResponse(
        request=request,
        name="project.html",
        context={
            "project": project,
            "scenes": scenes_sorted,
            "selected_scene": selected_scene,
            "has_final": has_final,
            "has_video": has_video,
            "has_audio": has_audio,
            "has_clip": has_clip,
            "animation_code": animation_code,
        },
    )


# ============================================================================
# Project Actions (HTMX / Form)
# ============================================================================

@app.post("/api/projects/new")
async def create_project(
    background_tasks: BackgroundTasks,
    topic: str = Form(...),
    scenes: int = Form(3),
    guidelines: str = Form(""),
):
    """Create a new project and kick off storyboard generation."""
    project, paths = init_project(
        topic=topic.strip(),
        global_guidelines=guidelines.strip() if guidelines else None,
        base_dir=artifacts_dir,
    )

    llm = get_llm()
    generate_storyboard(project, paths, llm, config, target_scenes=scenes)
    return RedirectResponse(url=f"/project/{project.job_id}", status_code=303)


@app.get("/api/projects/{job_id}/scenes/{scene_id}", response_class=HTMLResponse)
async def get_scene_editor(request: Request, job_id: str, scene_id: str):
    """HTMX partial returning the scene inspector for the selected scene."""
    project_dir = artifacts_dir / job_id
    project, paths = load_project(project_dir)
    scene = next((s for s in project.scenes if s.scene_id == scene_id), None)
    if not scene:
        raise HTTPException(status_code=404, detail="Scene not found")

    s_paths = get_scene_paths(paths.root, scene_id)
    has_video = s_paths.video_mp4.is_file()
    has_audio = s_paths.audio_wav.is_file()
    has_clip = s_paths.clip_mp4.is_file()

    animation_code = None
    if s_paths.animation_py.is_file():
        try:
            animation_code = s_paths.animation_py.read_text(encoding="utf-8")
        except Exception:
            pass

    return templates.TemplateResponse(
        request=request,
        name="partials/scene_editor.html",
        context={
            "project": project,
            "scene": scene,
            "has_video": has_video,
            "has_audio": has_audio,
            "has_clip": has_clip,
            "animation_code": animation_code,
        },
    )


@app.get("/api/projects/{job_id}/strip", response_class=HTMLResponse)
async def get_scene_strip(request: Request, job_id: str, active_scene_id: str | None = None):
    """HTMX partial returning the timeline strip cards."""
    project_dir = artifacts_dir / job_id
    project, _ = load_project(project_dir)
    scenes_sorted = sorted(project.scenes, key=lambda s: s.order)
    return templates.TemplateResponse(
        request=request,
        name="partials/scene_strip.html",
        context={
            "project": project,
            "scenes": scenes_sorted,
            "active_scene_id": active_scene_id or (scenes_sorted[0].scene_id if scenes_sorted else None),
        },
    )


# ============================================================================
# Surgical Scene Operations (HTMX)
# ============================================================================

@app.post("/api/projects/{job_id}/scenes/{scene_id}/voice", response_class=HTMLResponse)
async def redo_voice(request: Request, job_id: str, scene_id: str, narration: str = Form(None)):
    """Re-synthesize audio for a scene (optionally with updated narration text)."""
    project_dir = artifacts_dir / job_id
    project, paths = load_project(project_dir)
    tts = get_tts()

    redo_scene_audio(project, paths, scene_id, tts, config, narration_override=narration)
    resp = await get_scene_editor(request, job_id, scene_id)
    resp.headers["HX-Trigger"] = "refreshStrip"
    return resp


@app.post("/api/projects/{job_id}/scenes/{scene_id}/render", response_class=HTMLResponse)
async def redo_video(
    request: Request,
    job_id: str,
    scene_id: str,
    guidelines: str = Form(None),
    preview: bool = Form(True),
):
    """Re-generate animation code and render video for a scene."""
    project_dir = artifacts_dir / job_id
    project, paths = load_project(project_dir)
    llm = get_llm()

    redo_scene_video(
        project=project,
        project_paths=paths,
        scene_id=scene_id,
        provider=llm,
        config=config,
        guidelines=guidelines,
        preview=preview,
    )
    resp = await get_scene_editor(request, job_id, scene_id)
    resp.headers["HX-Trigger"] = "refreshStrip"
    return resp


@app.post("/api/projects/{job_id}/scenes/{scene_id}/redo_all", response_class=HTMLResponse)
async def redo_all(request: Request, job_id: str, scene_id: str):
    """Full audio-first re-render of scene: Voice -> Manim Codegen -> Render -> Mux."""
    project_dir = artifacts_dir / job_id
    project, paths = load_project(project_dir)
    llm = get_llm()
    tts = get_tts()

    redo_scene_all(project, paths, scene_id, llm, tts, config, preview=True)
    resp = await get_scene_editor(request, job_id, scene_id)
    resp.headers["HX-Trigger"] = "refreshStrip"
    return resp


@app.post("/api/projects/{job_id}/scenes/{scene_id}/edit", response_class=HTMLResponse)
async def update_scene(
    request: Request,
    job_id: str,
    scene_id: str,
    title: str = Form(None),
    narration: str = Form(None),
    visual_description: str = Form(None),
    guidelines: str = Form(None),
    status: str = Form(None),
):
    """Edit scene metadata text without re-rendering."""
    project_dir = artifacts_dir / job_id
    project, paths = load_project(project_dir)

    edit_scene_metadata(
        project, paths, scene_id,
        title=title, narration=narration,
        visual_description=visual_description,
        guidelines=guidelines,
        status=status,  # type: ignore[arg-type]
    )
    resp = await get_scene_editor(request, job_id, scene_id)
    resp.headers["HX-Trigger"] = "refreshStrip"
    return resp


@app.post("/api/projects/{job_id}/scenes/{scene_id}/approve", response_class=HTMLResponse)
async def approve_scene(request: Request, job_id: str, scene_id: str):
    """Toggle scene status to approved."""
    project_dir = artifacts_dir / job_id
    project, paths = load_project(project_dir)
    edit_scene_metadata(project, paths, scene_id, status="approved")
    resp = await get_scene_editor(request, job_id, scene_id)
    resp.headers["HX-Trigger"] = "refreshStrip"
    return resp


@app.post("/api/projects/{job_id}/scenes/add", response_class=HTMLResponse)
async def add_new_scene(
    request: Request,
    job_id: str,
    after_scene_id: str = Form(None),
    title: str = Form("New Scene"),
    narration: str = Form("Add narration text here..."),
    visual_description: str = Form("Visual description..."),
):
    """Insert a new scene into the timeline."""
    project_dir = artifacts_dir / job_id
    project, paths = load_project(project_dir)

    new_scene = add_scene(
        project, paths,
        after_scene_id=after_scene_id if after_scene_id else None,
        title=title, narration=narration,
        visual_description=visual_description,
    )
    resp = await get_scene_editor(request, job_id, new_scene.scene_id)
    resp.headers["HX-Trigger"] = "refreshStrip"
    return resp


@app.delete("/api/projects/{job_id}/scenes/{scene_id}")
async def delete_scene_endpoint(job_id: str, scene_id: str):
    """Delete a scene and redirect to project view."""
    project_dir = artifacts_dir / job_id
    project, paths = load_project(project_dir)
    delete_scene(project, paths, scene_id)
    return Response(status_code=200, headers={"HX-Redirect": f"/project/{job_id}"})


@app.post("/api/projects/{job_id}/render_all_pending", response_class=HTMLResponse)
async def render_all_pending_scenes(request: Request, job_id: str):
    """Batch-render audio and video for all scenes that are not yet complete."""
    project_dir = artifacts_dir / job_id
    project, paths = load_project(project_dir)
    llm = get_llm()
    tts = get_tts()

    for scene in sorted(project.scenes, key=lambda s: s.order):
        s_paths = get_scene_paths(paths.root, scene.scene_id)
        if not s_paths.clip_mp4.is_file():
            redo_scene_all(project, paths, scene.scene_id, llm, tts, config, preview=True)

    scenes_sorted = sorted(project.scenes, key=lambda s: s.order)
    selected_id = scenes_sorted[0].scene_id if scenes_sorted else ""
    resp = await get_scene_editor(request, job_id, selected_id)
    resp.headers["HX-Trigger"] = "refreshStrip"
    return resp


# ============================================================================
# Final Assembly
# ============================================================================

@app.post("/api/projects/{job_id}/assemble", response_class=HTMLResponse)
async def assemble_video(request: Request, job_id: str):
    """Concatenate all scene clips into final.mp4 and return the video player partial."""
    project_dir = artifacts_dir / job_id
    project, paths = load_project(project_dir)

    try:
        final_path = assemble_project(project, paths)
        has_final = True
        error_msg = None
    except Exception as exc:
        has_final = False
        error_msg = str(exc)

    return templates.TemplateResponse(
        request=request,
        name="partials/final_player.html",
        context={
            "project": project,
            "has_final": has_final,
            "error_msg": error_msg,
        },
    )
