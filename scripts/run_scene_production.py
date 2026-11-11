"""Real end-to-end production script for the scene-based video engine.

Usage:
    # Run full production on a topic
    uv run python scripts/run_scene_production.py --topic "How Bloom Filters Work"

    # Fast preview render (lower resolution/fps for testing)
    uv run python scripts/run_scene_production.py --topic "How Bloom Filters Work" --preview

    # Run step-by-step or resume an existing project
    uv run python scripts/run_scene_production.py --job-id <JOB_ID> --step voice
    uv run python scripts/run_scene_production.py --job-id <JOB_ID> --step render --preview
    uv run python scripts/run_scene_production.py --job-id <JOB_ID> --step assemble
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from vg.generate_voice import OpenRouterTTSProvider
from vg.core_utils import load_config
from vg.research import OpenRouterLLMProvider
from vg.scenes import (
    assemble_project,
    generate_scene_animation,
    generate_storyboard,
    get_project_paths,
    get_scene_paths,
    init_project,
    load_project,
    mux_scene_clip,
    render_scene_audio,
    render_scene_video,
)

DEFAULT_TOPIC = "How Bloom Filters Work"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run scene-based production with real LLM and TTS APIs.")
    parser.add_argument("--topic", default=DEFAULT_TOPIC, help=f"Topic to explain (default: '{DEFAULT_TOPIC}')")
    parser.add_argument("--job-id", default=None, help="Resume an existing project job ID")
    parser.add_argument("--scenes", type=int, default=3, help="Target number of scenes (default: 3)")
    parser.add_argument(
        "--step",
        choices=["all", "storyboard", "voice", "render", "mux", "assemble"],
        default="all",
        help="Pipeline step to execute (default: all)",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Render in fast preview mode (-ql, 480p15)",
    )
    parser.add_argument(
        "--guidelines",
        default="High-contrast modern engineering visuals, dark theme, smooth Manim animations.",
        help="Global visual and animation guidelines",
    )
    args = parser.parse_args()

    config = load_config()
    print("=" * 65)
    print("🎬 VG SCENE-BASED REAL PRODUCTION RUNNER")
    print("=" * 65)
    print(f"LLM Research Model: {config.llm_model}")
    print(f"Code Generation Model: {config.effective_code_model}")
    print(f"TTS Provider/Model: {config.tts_provider} / {config.tts_model} ({config.tts_voice})")
    print(f"Mode: {'Fast Preview' if args.preview else 'Full Production'}")
    print("=" * 65)

    llm = OpenRouterLLMProvider(config)
    tts = OpenRouterTTSProvider(config)

    # 1. Project Initialization / Loading
    if args.job_id:
        project_dir = config.output_dir / args.job_id
        if not project_dir.is_dir():
            print(f"❌ Error: Project directory {project_dir} does not exist.")
            return 1
        project, paths = load_project(project_dir)
        print(f"📂 Loaded existing project: {project.job_id} ({len(project.scenes)} scenes)")
    else:
        project, paths = init_project(
            topic=args.topic,
            global_guidelines=args.guidelines,
            base_dir=config.output_dir,
        )
        print(f"✨ Initialized new project: {project.job_id}")
        print(f"📁 Project location: {paths.root.resolve()}")

    start_time = time.time()

    # Step: Storyboard
    if args.step in ("all", "storyboard"):
        print("\n" + "-" * 50)
        print(f"📋 Step 1: Researching & Generating Storyboard ({args.scenes} scenes)...")
        print("-" * 50)
        project = generate_storyboard(
            project=project,
            project_paths=paths,
            provider=llm,
            config=config,
            target_scenes=args.scenes,
        )
        print(f"✅ Generated {len(project.scenes)} scenes:")
        for s in project.scenes:
            print(f"   [{s.scene_id}] {s.title} ({len(s.narration.split())} words)")

    if args.step == "storyboard":
        print(f"\n✨ Storyboard complete! Inspect: {paths.project_json}")
        return 0

    # Step: Voice
    if args.step in ("all", "voice"):
        print("\n" + "-" * 50)
        print("🎙️ Step 2: Synthesizing Spoken Audio per Scene (TTS)...")
        print("-" * 50)
        for s in project.scenes:
            print(f"   Synthesizing audio for [{s.scene_id}]: '{s.title}'...")
            dur = render_scene_audio(project, paths, s.scene_id, tts, config)
            print(f"   ✓ {s.scene_id} audio ready: {dur:.2f}s")
        print("✅ All scene voiceovers synthesized!")

    if args.step == "voice":
        print(f"\n✨ Voiceover synthesis complete! Inspect: {paths.scenes_dir}")
        return 0

    # Step: Render
    if args.step in ("all", "render"):
        print("\n" + "-" * 50)
        print(f"🎨 Step 3: Generating Manim Code & Rendering ({'Preview' if args.preview else 'Full Quality'})...")
        print("-" * 50)
        for s in project.scenes:
            print(f"\n   --- Scene [{s.scene_id}]: {s.title} ---")
            print(f"   Generating animation code (paced to {s.duration_s}s)...")
            generate_scene_animation(project, paths, s.scene_id, llm, config)
            print(f"   Rendering Manim scene...")
            render_res = render_scene_video(
                project=project,
                project_paths=paths,
                scene_id=s.scene_id,
                config=config,
                preview=args.preview,
                provider=llm,
            )
            if not render_res.success:
                print(f"   ❌ Render failed for {s.scene_id} (phase: {render_res.failed_phase}): {render_res.error_detail}")
                return 1
            print(f"   ✓ Rendered {s.scene_id} video successfully ({render_res.attempts} attempt(s)).")
        print("\n✅ All scene videos rendered!")

    # Step: Mux
    if args.step in ("all", "render", "mux"):
        print("\n" + "-" * 50)
        print("🎬 Step 4: Muxing Standalone Scene Clips (Video + Audio)...")
        print("-" * 50)
        for s in project.scenes:
            clip = mux_scene_clip(paths, s.scene_id)
            print(f"   ✓ [{s.scene_id}] clip ready: {clip.resolve()}")
        print("✅ All scene preview clips muxed!")

    if args.step in ("render", "mux"):
        print(f"\n✨ Render/Mux complete! Inspect scene clips in: {paths.scenes_dir}")
        return 0

    # Step: Assemble
    if args.step in ("all", "assemble"):
        print("\n" + "-" * 50)
        print("🎞️ Step 5: Assembling Final Explainer Video (Concatenating Clips)...")
        print("-" * 50)
        final_mp4 = assemble_project(project, paths)
        elapsed = time.time() - start_time
        print("\n" + "=" * 65)
        print(f"🎉 FINAL VIDEO READY: {final_mp4.resolve()}")
        print(f"📦 File Size: {final_mp4.stat().st_size / (1024 * 1024):.2f} MB")
        print(f"⏱️ Total Production Time: {elapsed:.1f}s")
        print("=" * 65)

    return 0


if __name__ == "__main__":
    sys.exit(main())
