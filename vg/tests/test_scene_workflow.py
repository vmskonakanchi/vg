"""Unit and integration tests for vg.scenes workflow engine."""
from __future__ import annotations

import io
import json
import math
import wave
from pathlib import Path

import pytest

from vg.models import Citation, Config, LLMResearchResponse, ResearchConnectivity
from vg.scenes import (
    add_scene,
    assemble_project,
    delete_scene,
    edit_scene_metadata,
    generate_scene_animation,
    generate_storyboard,
    get_scene_paths,
    init_project,
    load_project,
    mux_scene_clip,
    redo_scene_audio,
    redo_scene_video,
    render_scene_audio,
    render_scene_video,
    reorder_scenes,
)


def _synthetic_wav(duration_s: float = 1.0, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        num_frames = int(duration_s * sample_rate)
        frames = bytearray()
        for i in range(num_frames):
            val = int(14000 * math.sin(2 * math.pi * 440 * (i / sample_rate)))
            frames.extend(val.to_bytes(2, byteorder="little", signed=True))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class FakeLLM:
    def connectivity_check(self) -> ResearchConnectivity:
        return ResearchConnectivity(web_search_available=True, citations_returned=1, detail="OK")

    def research(self, topic: str, timeout_s: int):
        return LLMResearchResponse(
            content=f"Research on {topic}",
            citations=[Citation(url="https://docs.example.com", title="Example Docs")],
        )

    def _create(self, messages: list[dict[str, str]], timeout_s: int, model: str | None = None):
        content = messages[-1].get("content", "")
        if "Generate the structured JSON scene breakdown" in content:
            scenes = [
                {
                    "title": "Scene 1 Title",
                    "narration": "First scene narration.",
                    "visual_description": "First visual circle.",
                    "technical_claims": ["Claim 1"],
                },
                {
                    "title": "Scene 2 Title",
                    "narration": "Second scene narration.",
                    "visual_description": "Second visual square.",
                    "technical_claims": ["Claim 2"],
                },
            ]
            msg = type("Msg", (), {"content": json.dumps(scenes)})()
        else:
            code = (
                "from manim import *\n"
                "class SceneAnimation(Scene):\n"
                "    def construct(self):\n"
                "        self.play(Create(Circle()), run_time=0.5)\n"
                "        self.wait(0.5)\n"
            )
            msg = type("Msg", (), {"content": code})()
        return type("Resp", (), {"choices": [type("Choice", (), {"message": msg})()]})()


class FakeTTS:
    def synthesize(self, text: str, model: str, voice: str, timeout_s: int, response_format: str = "mp3") -> bytes:
        return _synthetic_wav(1.0)


@pytest.fixture
def scene_config(tmp_path: Path) -> Config:
    return Config(
        openrouter_api_key="mock",
        llm_model="mock",
        tts_provider="openrouter",
        tts_model="mock",
        tts_voice="mock",
        output_dir=tmp_path,
        render_fps=15.0,
        render_width=640,
        render_height=360,
    )


def test_scene_lifecycle(tmp_path: Path, scene_config: Config):
    llm = FakeLLM()
    tts = FakeTTS()

    # 1. Init
    project, paths = init_project("Test Topic", base_dir=tmp_path, job_id="test-job")
    assert paths.project_json.is_file()

    # 2. Storyboard
    project = generate_storyboard(project, paths, llm, scene_config, target_scenes=2)
    assert len(project.scenes) == 2

    # 3. Voice
    dur = render_scene_audio(project, paths, "scene-1", tts, scene_config)
    assert dur > 0

    # 4. Render
    anim_path = generate_scene_animation(project, paths, "scene-1", llm, scene_config)
    assert anim_path.is_file()
    res = render_scene_video(project, paths, "scene-1", scene_config, preview=True, provider=llm)
    assert res.success

    # 5. Mux
    clip = mux_scene_clip(paths, "scene-1")
    assert clip.is_file()

    # 6. Re-voice scene-2 & render scene-2
    render_scene_audio(project, paths, "scene-2", tts, scene_config)
    generate_scene_animation(project, paths, "scene-2", llm, scene_config)
    res2 = render_scene_video(project, paths, "scene-2", scene_config, preview=True, provider=llm)
    assert res2.success
    mux_scene_clip(paths, "scene-2")

    # 7. Assemble
    final_mp4 = assemble_project(project, paths)
    assert final_mp4.is_file()
    assert project.status == "assembled"

    # 8. Reload
    loaded, _ = load_project(paths.root)
    assert len(loaded.scenes) == 2
    assert loaded.status == "assembled"


def test_scene_mutations(tmp_path: Path):
    project, paths = init_project("Mutation Test", base_dir=tmp_path, job_id="mut-job")
    s1 = add_scene(project, paths, None, "Scene 1", "Narration 1", "Visual 1")
    s2 = add_scene(project, paths, None, "Scene 2", "Narration 2", "Visual 2")
    assert len(project.scenes) == 2

    edit_scene_metadata(project, paths, s1.scene_id, title="Updated Title")
    assert project.scenes[0].title == "Updated Title"

    reorder_scenes(project, paths, [s2.scene_id, s1.scene_id])
    assert project.scenes[0].scene_id == s2.scene_id

    delete_scene(project, paths, s1.scene_id)
    assert len(project.scenes) == 1
    assert project.scenes[0].scene_id == s2.scene_id
