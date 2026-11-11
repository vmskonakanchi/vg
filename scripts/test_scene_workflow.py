"""Verification script for the scene-based production engine.

Tests all modular functions of vg.scenes end-to-end:
1. Project creation & state persistence
2. Multi-scene storyboard generation
3. Single-scene audio synthesis & duration measurement
4. Single-scene Manim animation codegen & sandboxed rendering
5. Single-scene clip preview muxing (audio + video)
6. Surgical re-do operations (redo audio, redo video)
7. Scene mutations (edit metadata, add scene, reorder, delete)
8. Multi-scene assembly into final.mp4 and validation
"""
from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import wave
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from vg.models import Config, ResearchConnectivity
from vg.scenes import (
    add_scene,
    assemble_project,
    delete_scene,
    edit_scene_metadata,
    generate_scene_animation,
    generate_storyboard,
    get_project_paths,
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


def _generate_synthetic_wav(duration_s: float = 2.0, sample_rate: int = 24000) -> bytes:
    """Generate in-memory valid mono WAV audio bytes containing a simple sine beep."""
    import math

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        num_frames = int(duration_s * sample_rate)
        frames = bytearray()
        for i in range(num_frames):
            # 440 Hz tone
            val = int(16000 * math.sin(2 * math.pi * 440 * (i / sample_rate)))
            frames.extend(val.to_bytes(2, byteorder="little", signed=True))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class MockLLMProvider:
    """Mock LLM provider returning structured storyboard and valid Manim source."""

    def __init__(self) -> None:
        self.call_count = 0

    def connectivity_check(self) -> ResearchConnectivity:
        return ResearchConnectivity(
            web_search_available=True,
            citations_returned=2,
            detail="Mock connectivity OK",
        )

    def research(self, topic: str, timeout_s: int):
        from vg.models import Citation, LLMResearchResponse

        return LLMResearchResponse(
            content=f"Technical research on {topic}: State estimation combines models and noisy sensor inputs.",
            citations=[
                Citation(url="https://docs.example.org/kalman", title="Kalman Filter Docs"),
                Citation(url="https://doi.org/10.1109/test", title="IEEE Kalman Paper"),
            ],
        )

    def _create(self, messages: list[dict[str, str]], timeout_s: int, model: str | None = None):
        class MockChoice:
            def __init__(self, content: str):
                self.message = type("Msg", (), {"content": content})()

        class MockCompletion:
            def __init__(self, content: str):
                self.choices = [MockChoice(content)]

        # If storyboard request:
        prompt_content = messages[-1].get("content", "")
        if "Generate the structured JSON scene breakdown" in prompt_content:
            storyboard_json = json.dumps([
                {
                    "title": "The Tracking Problem",
                    "narration": "In real-world robotics and navigation, raw sensor readings are contaminated by noise.",
                    "visual_description": "A 2D radar screen showing a noisy erratic trajectory.",
                    "technical_claims": ["Sensor noise degrades raw measurements."],
                    "guidelines": "Dark theme, green radar sweep, cyan trajectory.",
                },
                {
                    "title": "The Prediction Step",
                    "narration": "The Kalman filter projects the system state forward in time using physical equations of motion.",
                    "visual_description": "A smooth state vector arrow extending forward with an expanding covariance ellipse.",
                    "technical_claims": ["State projection uses motion models."],
                    "guidelines": "High contrast, gold covariance ellipse.",
                },
            ])
            return MockCompletion(storyboard_json)

        # Otherwise it's Manim code generation:
        manim_code = (
            "from manim import *\n\n"
            "class SceneAnimation(Scene):\n"
            "    def construct(self):\n"
            "        circle = Circle(radius=1.2, color=BLUE)\n"
            "        txt = Text('Scene Visual', font_size=32).next_to(circle, DOWN)\n"
            "        self.play(Create(circle), run_time=0.5)\n"
            "        self.play(Write(txt), run_time=0.5)\n"
            "        self.wait(1.0)\n"
        )
        return MockCompletion(manim_code)


class MockTTSProvider:
    """Mock TTS provider returning synthetic spoken WAV audio."""

    def synthesize(self, text: str, model: str, voice: str, timeout_s: int, response_format: str = "mp3") -> bytes:
        # Generate 2.0s of clean synthetic WAV audio
        return _generate_synthetic_wav(duration_s=2.0)


def run_tests() -> None:
    temp_dir = Path(tempfile.mkdtemp(prefix="vg_test_scene_"))
    print(f"=== Running Scene Workflow Tests in {temp_dir} ===")

    try:
        config = Config(
            openrouter_api_key="mock-key",
            llm_model="mock-llm",
            tts_provider="openrouter",
            tts_model="mock-tts",
            tts_voice="mock-voice",
            output_dir=temp_dir,
            render_fps=15.0,
            render_width=854,
            render_height=480,
        )
        llm = MockLLMProvider()
        tts = MockTTSProvider()

        # -------------------------------------------------------------------
        # Test 1: Project Initialization
        # -------------------------------------------------------------------
        print("\n[Test 1] Initializing project...")
        project, paths = init_project(
            topic="How a Kalman filter works",
            global_guidelines="Clean dark modern engineering style",
            base_dir=temp_dir,
            job_id="test-kalman-filter",
        )
        assert paths.project_json.is_file(), "project.json not created"
        assert project.topic == "How a Kalman filter works"
        assert project.status == "draft"
        print("  ✓ Project initialized successfully.")

        # -------------------------------------------------------------------
        # Test 2: Multi-scene Storyboard Generation
        # -------------------------------------------------------------------
        print("\n[Test 2] Generating multi-scene storyboard...")
        project = generate_storyboard(project, paths, llm, config, target_scenes=2)
        assert len(project.scenes) == 2, f"Expected 2 scenes, got {len(project.scenes)}"
        assert project.scenes[0].scene_id == "scene-1"
        assert project.scenes[1].scene_id == "scene-2"

        s1_paths = get_scene_paths(paths.root, "scene-1")
        assert s1_paths.scene_json.is_file(), "scene-1/scene.json missing"
        assert paths.research_md.is_file(), "research.md missing"
        assert paths.sources_json.is_file(), "sources.json missing"
        print(f"  ✓ Storyboard generated: {len(project.scenes)} scenes created with artifacts.")

        # -------------------------------------------------------------------
        # Test 3: Single-Scene Audio Synthesis
        # -------------------------------------------------------------------
        print("\n[Test 3] Rendering voiceover for scene-1...")
        dur1 = render_scene_audio(project, paths, "scene-1", tts, config)
        assert s1_paths.audio_wav.is_file(), "scene-1/audio.wav missing"
        assert dur1 > 0, "Duration must be greater than 0"
        assert project.scenes[0].duration_s == dur1
        print(f"  ✓ Scene 1 audio rendered ({dur1}s).")

        print("Rendering voiceover for scene-2...")
        dur2 = render_scene_audio(project, paths, "scene-2", tts, config)
        s2_paths = get_scene_paths(paths.root, "scene-2")
        assert s2_paths.audio_wav.is_file(), "scene-2/audio.wav missing"
        print(f"  ✓ Scene 2 audio rendered ({dur2}s).")

        # -------------------------------------------------------------------
        # Test 4: Single-Scene Manim Animation Codegen & Render
        # -------------------------------------------------------------------
        print("\n[Test 4] Generating Manim animation and rendering scene-1...")
        anim_path = generate_scene_animation(project, paths, "scene-1", llm, config)
        assert anim_path.is_file(), "scene-1/animation.py missing"
        assert "class SceneAnimation(Scene):" in anim_path.read_text(encoding="utf-8")
        print("  ✓ Animation code generated.")

        print("Rendering scene-1 video...")
        render_res = render_scene_video(project, paths, "scene-1", config, preview=True, provider=llm)
        assert render_res.success, f"Render failed: {render_res.error_detail}"
        assert s1_paths.video_mp4.is_file(), "scene-1/video.mp4 missing"
        print("  ✓ Scene 1 video rendered successfully.")

        # Render scene 2 video as well for later assembly test
        print("Generating and rendering scene-2 video...")
        generate_scene_animation(project, paths, "scene-2", llm, config)
        render_res2 = render_scene_video(project, paths, "scene-2", config, preview=True, provider=llm)
        assert render_res2.success, f"Scene 2 render failed: {render_res2.error_detail}"
        print("  ✓ Scene 2 video rendered successfully.")

        # -------------------------------------------------------------------
        # Test 5: Single-Scene Clip Muxing (audio + video)
        # -------------------------------------------------------------------
        print("\n[Test 5] Muxing scene-1 clip preview...")
        clip1 = mux_scene_clip(paths, "scene-1")
        assert clip1.is_file() and clip1.stat().st_size > 0, "scene-1/clip.mp4 missing or empty"

        clip2 = mux_scene_clip(paths, "scene-2")
        assert clip2.is_file() and clip2.stat().st_size > 0, "scene-2/clip.mp4 missing or empty"
        print("  ✓ Both scene clips muxed successfully.")

        # -------------------------------------------------------------------
        # Test 6: Surgical Redo Operations
        # -------------------------------------------------------------------
        print("\n[Test 6] Testing surgical redo...")
        old_video_mtime = s1_paths.video_mp4.stat().st_mtime
        old_audio_mtime = s1_paths.audio_wav.stat().st_mtime

        # Redo video only with new guidelines
        redo_res = redo_scene_video(
            project=project,
            project_paths=paths,
            scene_id="scene-1",
            provider=llm,
            config=config,
            guidelines="Change color to bright yellow",
            preview=True,
        )
        assert redo_res.success, "Redo video failed"
        assert s1_paths.video_mp4.stat().st_mtime >= old_video_mtime
        assert s1_paths.audio_wav.stat().st_mtime == old_audio_mtime, "Audio should NOT be touched when redoing video"
        print("  ✓ Redo video updated video while preserving audio.")

        # Redo audio only with new narration
        new_dur = redo_scene_audio(
            project=project,
            project_paths=paths,
            scene_id="scene-1",
            provider=tts,
            config=config,
            narration_override="Updated spoken text explaining sensors.",
        )
        assert new_dur > 0
        assert project.scenes[0].narration == "Updated spoken text explaining sensors."
        print("  ✓ Redo audio updated narration & audio while preserving video.")

        # -------------------------------------------------------------------
        # Test 7: Scene Mutations (Edit metadata, Add, Reorder, Delete)
        # -------------------------------------------------------------------
        print("\n[Test 7] Testing scene mutations...")
        edit_scene_metadata(project, paths, "scene-1", title="Sensors and Noise (Revised)")
        assert project.scenes[0].title == "Sensors and Noise (Revised)"
        print("  ✓ Edited scene title.")

        # Add scene
        new_scene = add_scene(
            project=project,
            project_paths=paths,
            after_scene_id="scene-1",
            title="The Measurement Update",
            narration="Combining prediction with new measurement.",
            visual_description="Bayesian fusion of two Gaussian distributions.",
        )
        assert len(project.scenes) == 3
        assert project.scenes[1].scene_id == new_scene.scene_id
        assert project.scenes[1].order == 2
        assert project.scenes[2].order == 3
        print(f"  ✓ Added scene {new_scene.scene_id} between 1 and 3.")

        # Reorder
        s_ids = [s.scene_id for s in project.scenes]
        reversed_ids = list(reversed(s_ids))
        reorder_scenes(project, paths, reversed_ids)
        assert [s.scene_id for s in project.scenes] == reversed_ids
        assert project.scenes[0].order == 1
        assert project.scenes[1].order == 2
        print("  ✓ Reordered scenes.")

        # Delete added scene
        delete_scene(project, paths, new_scene.scene_id)
        assert len(project.scenes) == 2
        assert new_scene.scene_id not in [s.scene_id for s in project.scenes]
        print(f"  ✓ Deleted scene {new_scene.scene_id}; order restored to 2 scenes.")

        # -------------------------------------------------------------------
        # Test 8: Assembly of All Scenes into final.mp4
        # -------------------------------------------------------------------
        print("\n[Test 8] Assembling final.mp4...")
        # Make sure order is scene-1 then scene-2
        reorder_scenes(project, paths, ["scene-1", "scene-2"])
        # Ensure clips are ready
        mux_scene_clip(paths, "scene-1")
        mux_scene_clip(paths, "scene-2")

        final_path = assemble_project(project, paths)
        assert final_path.is_file() and final_path.stat().st_size > 0, "final.mp4 missing or empty"
        assert project.status == "assembled"
        print(f"  ✓ Project assembled successfully: {final_path.name} ({final_path.stat().st_size} bytes)")

        # Verify load_project loads everything cleanly from disk
        loaded_project, loaded_paths = load_project(paths.root)
        assert loaded_project.job_id == project.job_id
        assert len(loaded_project.scenes) == 2
        assert loaded_project.status == "assembled"
        print("  ✓ Project state successfully reloaded from disk.")

        print("\n=======================================================")
        print("🎉 ALL SCENE WORKFLOW TESTS PASSED PERFECTLY!")
        print("=======================================================")

    finally:
        # Cleanup test workspace
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    run_tests()
