"""Tests for FastAPI web application routes and templates."""
from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from vg.scenes.models import SceneData, SceneProject, SceneStatus
from vg.scenes.project import get_scene_paths, init_project, save_project, save_scene
from vg.web.app import app


@pytest.fixture
def mock_project(tmp_path: Path):
    """Create a temporary project for testing web routes."""
    with patch("vg.web.app.artifacts_dir", tmp_path):
        proj, paths = init_project("Test Webapp Topic", base_dir=tmp_path)
        scene1 = SceneData(
            scene_id="scene-1",
            order=1,
            title="Introduction Scene",
            narration="Welcome to the webapp test scene.",
            visual_description="A stick figure waving hello.",
            guidelines="Keep it simple.",
            status="draft",
            duration_s=5.0,
        )
        s_paths = get_scene_paths(paths.root, scene1.scene_id)
        save_scene(scene1, s_paths)
        proj.scenes.append(scene1)
        save_project(proj, paths)

        # Create dummy media files
        scene_dir = paths.scenes_dir / "scene-1"
        scene_dir.mkdir(parents=True, exist_ok=True)
        (scene_dir / "audio.wav").write_bytes(b"RIFFdummywav")
        (scene_dir / "video.mp4").write_bytes(b"dummyvideo")
        (scene_dir / "clip.mp4").write_bytes(b"dummyclip")
        (scene_dir / "animation.py").write_text("# Manim test code\nfrom manim import *", encoding="utf-8")

        yield proj, paths, tmp_path


def test_index_dashboard(mock_project):
    proj, paths, tmp_path = mock_project
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "Scene Studio" in response.text
    assert "Test Webapp Topic" in response.text


def test_project_page(mock_project):
    proj, paths, tmp_path = mock_project
    client = TestClient(app)
    response = client.get(f"/project/{proj.job_id}")
    assert response.status_code == 200
    assert "Test Webapp Topic" in response.text
    assert "Introduction Scene" in response.text
    assert "SCENE 1" in response.text


def test_scene_inspector_partial(mock_project):
    proj, paths, tmp_path = mock_project
    client = TestClient(app)
    response = client.get(f"/api/projects/{proj.job_id}/scenes/scene-1")
    assert response.status_code == 200
    assert "Introduction Scene" in response.text
    assert "Welcome to the webapp test scene." in response.text
    assert "animation.py" in response.text


def test_scene_strip_partial(mock_project):
    proj, paths, tmp_path = mock_project
    client = TestClient(app)
    response = client.get(f"/api/projects/{proj.job_id}/strip")
    assert response.status_code == 200
    assert "SCENE 1" in response.text
    assert "Introduction Scene" in response.text


def test_edit_scene_metadata(mock_project):
    proj, paths, tmp_path = mock_project
    client = TestClient(app)
    response = client.post(
        f"/api/projects/{proj.job_id}/scenes/scene-1/edit",
        data={
            "title": "Updated Scene Title",
            "narration": "Updated narration text.",
            "visual_description": "Updated visuals.",
            "guidelines": "Updated guidelines.",
            "status": "draft",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("HX-Trigger") == "refreshStrip"
    assert "Updated Scene Title" in response.text
    assert "Updated narration text." in response.text


def test_approve_scene(mock_project):
    proj, paths, tmp_path = mock_project
    client = TestClient(app)
    response = client.post(f"/api/projects/{proj.job_id}/scenes/scene-1/approve")
    assert response.status_code == 200
    assert response.headers.get("HX-Trigger") == "refreshStrip"
    assert "approved" in response.text.lower()


def test_add_scene(mock_project):
    proj, paths, tmp_path = mock_project
    client = TestClient(app)
    response = client.post(
        f"/api/projects/{proj.job_id}/scenes/add",
        data={
            "title": "Second Scene",
            "narration": "Narration for scene 2.",
            "visual_description": "Visuals for scene 2.",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("HX-Trigger") == "refreshStrip"
    assert "Second Scene" in response.text


def test_delete_scene(mock_project):
    proj, paths, tmp_path = mock_project
    client = TestClient(app)
    response = client.delete(f"/api/projects/{proj.job_id}/scenes/scene-1")
    assert response.status_code == 200
    assert response.headers.get("HX-Redirect") == f"/project/{proj.job_id}"
