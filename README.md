# VG — Scene-Based Engineering Video Production Studio

VG is a scene-based production system and visual studio that transforms complex technical topics into narrated, animated technical explainer videos using Manim and AI.

Instead of monolithic "one-shot" video generation that forces you to re-render the entire video when a single word or animation fails, VG splits videos into **discrete, independently renderable scenes**. You can inspect each scene's audio, video, narration, and code in a local web studio, edit or regenerate only what's needed, and stitch the final video seamlessly.

---

## Key Highlights

- **Scene-Based Architecture**: Topics are broken into 3–6 focused scenes (15–30s each) with grounded web research, technical claims, and visual directives.
- **Audio-First Precise Pacing**: Synthesizes narration audio first, measures exact duration down to milliseconds, and strictly constrains Manim code generation to fit the audio length.
- **Minimal Local Web Studio**: Built with **FastAPI**, **HTMX**, **Alpine.js**, and **Tailwind CSS**. Zero npm/Node build steps, fast reactivity, and dark-mode UI.
- **Surgical Mutations**: Change a single scene's narration or animation guidelines and re-render only that scene (`[⚡ Redo Both]`, `[🎤 Redo Voice]`, or `[🎬 Redo Video]`) without touching the rest of the video.
- **Instant Final Assembly**: Concatenates individual scene clips (`clip.mp4`) into `final.mp4` using FFmpeg stream copy or clean re-encoding.

---

## Web Studio Overview

Run `vg serve` to launch the local web studio at `http://127.0.0.1:8000`:

- **Project Dashboard**: View all video projects, current status, scene counts, and create new explainer videos with topic, scene count, and visual guideline prompts.
- **Interactive Timeline Strip**: Horizontal sequence of scene cards with real-time status badges (`draft`, `audio_ready`, `video_ready`, `approved`), duration meters, and "+ Add Scene" button.
- **Split Scene Inspector**:
  - **Media Preview**: Synced video player (`clip.mp4`) and standalone voiceover audio player (`audio.wav`) streamed directly via HTTP range requests.
  - **Surgical Action Buttons**: One-click re-renders with live HTMX spinners for voice, video, or both.
  - **Scripting & Pacing Meter**: Live word counter and estimated speaking duration (`Est. ~Xs`), editable visual descriptions, and scene-specific guidelines.
  - **Manim Code Inspector**: Expandable view of the generated `animation.py` script for debugging and verification.
  - **Scene Approval & Management**: Mark scenes as approved or delete unwanted scenes.
- **Final Assembly Player**: One-click assembly stitches all scene clips into `final.mp4` and embeds a full preview player with a direct download button.

---

## Requirements

- Python 3.13 or later
- [`uv`](https://docs.astral.sh/uv/) package manager
- **FFmpeg & FFprobe**: Must be installed and available on your system `PATH` (e.g., `sudo apt install ffmpeg` or `brew install ffmpeg`).
- Manim 0.22.0 (managed automatically via `pyproject.toml`)
- OpenRouter API key (supports Claude 3.5/3.7 Sonnet, ElevenLabs TTS, OpenAI TTS, etc.)

---

## Setup

1. **Install dependencies**:
   ```bash
   uv sync
   ```

2. **Configure environment**:
   ```bash
   cp .env.example .env
   # Edit .env and configure your OPENROUTER_API_KEY, LLM_MODEL, and TTS settings
   ```

All configuration settings are documented in [`.env.example`](.env.example).

---

## Usage

### 1. Launch the Web Studio (Recommended)

Start the local server:

```bash
vg serve
# or with auto-reload and custom port:
vg serve --port 8000 --reload
```

Then open **`http://127.0.0.1:8000`** in your browser.

### 2. Headless CLI Production

You can also run full scene-based production headlessly from the terminal:

```bash
# Produce a 3-scene explainer video
vg run --topic "How Bloom Filters Work" --scenes 3

# Run fast low-resolution preview mode
vg run --topic "How Bloom Filters Work" --scenes 3 --preview
```

---

## Project & Artifacts Layout

Each project is stored under `artifacts/<job_id>/`:

```
artifacts/20261111T103705Z-how-bloom-filters-work/
├── project.json            # Master project state, global guidelines, scene manifest
├── research.md             # Grounded research report and citations
├── final.mp4               # Assembled final video
└── scenes/
    ├── scene-1/
    │   ├── scene.json      # Metadata, title, narration text, duration, status
    │   ├── audio.wav       # Synthesized voiceover audio (measured duration)
    │   ├── animation.py    # Manim Python scene code paced to audio.wav
    │   ├── video.mp4       # Rendered silent Manim video
    │   └── clip.mp4        # Muxed scene clip (audio + video synced)
    ├── scene-2/
    │   └── ...
    └── scene-3/
        └── ...
```

---

## Testing

Run unit tests and verification suites:

```bash
# Run web app route tests and scene workflow tests
uv run pytest vg/tests/test_scene_workflow.py vg/tests/test_web_app.py -v

# Run the full test suite
uv run pytest
```
