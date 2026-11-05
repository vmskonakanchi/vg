# VG — Engineering Video Generator

VG is a minimal Python command-line tool that turns a single topic string into
a narrated technical explainer MP4.

By default, VG runs an **audio-first** pipeline so that animations are paced
accurately to the narration audio:

Topic → Research → Voiceover (TTS) → **human audio approval** →
Manim animation code generation (paced to audio) → preview render →
**human video approval** → final full-quality render → FFmpeg assembly →
final validation → `final.mp4`.

Two mandatory human gates exist: you must approve the synthesized voiceover,
and you must approve the silent animation before final assembly.

*(VG can also run in video-first mode by passing `--no-audio-first`, where
silent video is generated and approved before TTS is invoked).*

## Requirements

- Python 3.13 or later
- [`uv`](https://docs.astral.sh/uv/) for dependency and environment management
- Manim 0.22.0 (pinned; the renderer enforces this exact version)
- An OpenRouter API key (used for LLM research, Manim code generation, TTS, and optional thumbnail/description generation)
- **FFmpeg must be installed and available on your `PATH`.** It is not managed
  by `uv`; install it with your system package manager (for example
  `brew install ffmpeg` on macOS or `apt install ffmpeg` on Debian/Ubuntu).
  Its availability is verified at runtime before any FFmpeg-dependent command.

## Setup

Install the dependencies into a managed virtual environment:

```bash
uv sync
```

Then copy the example environment file and fill in your values:

```bash
cp .env.example .env
# edit .env — set OPENROUTER_API_KEY, LLM_MODEL, TTS_PROVIDER/MODEL/VOICE, etc.
```

Every configurable setting is documented in [`.env.example`](.env.example).

## Pre-flight checks

Before doing paid work, VG runs two preconditions and fails early with a clear
message if either does not pass:

1. **OpenRouter web-browsing probe** — a minimal web-search request confirms
   the configured LLM model can browse the live web and returns at least one
   citation. This runs before any paid research call (and during a dry run).
2. **FFmpeg availability** — `ffmpeg` and `ffprobe` must resolve on `PATH`
   (verified via `ffmpeg -version` / `ffprobe -version`) within 5 seconds. If
   FFmpeg is missing, VG stops before starting any video assembly work.

You can validate configuration and run both pre-flight checks without making
paid calls or executing generated code by using dry-run mode (set `DRY_RUN=true`
in `.env`).

## Usage

### Full pipeline

```bash
# Produce video using the default audio-first pipeline (includes both human approval gates)
uv run vg produce --topic "How a Kalman filter works"

# Run with custom animation guidelines (file path or prompt string)
uv run vg produce --topic "How a Kalman filter works" --guidelines "Use dark theme and high contrast"

# Use legacy video-first pipeline
uv run vg produce --topic "How a Kalman filter works" --no-audio-first

# Assembly controls (optional overrides)
uv run vg produce --topic "How a Kalman filter works" \
  --audio-speed 0.95 \
  --sync-mode stretch \
  --no-interactive
```

`produce` command options:
- `--topic`: The subject to explain (required).
- `--guidelines`: Custom prompt guidelines or file path for Manim animation code generation.
- `--audio-first` / `--no-audio-first`: Voiceover-first with duration-paced animation (default: `--audio-first`).
- `--audio-speed`: Voiceover speed multiplier (`0.5` to `2.0`, e.g. `0.9` to slow down by 10%).
- `--sync-mode`: Assembly sync strategy (`interactive`, `stretch`, `pad`, or `exact`).
- `--no-interactive`: Disable interactive prompts during assembly.

### Step-by-step & resuming

Each run writes all intermediate artifacts under `artifacts/<job_id>/`, so
expensive stages can be inspected and resumed. The per-stage commands reuse
valid upstream artifacts already on disk:

```bash
uv run vg research --topic "How a Kalman filter works"  # creates job: research.md, sources.json, script.json
uv run vg render   --job-id <job-id>                    # generate animation.py + render video_silent.mp4
uv run vg voice    --job-id <job-id>                    # synthesize voiceover.wav
uv run vg assemble --job-id <job-id>                    # mux silent video + voiceover → final.mp4
```

`assemble` muxes the rendered silent video with the generated voiceover and validates
the result; because those inputs were approved when produced, it runs no additional gate.

### Thumbnails and YouTube descriptions

VG includes commands to generate YouTube-ready metadata and thumbnails:

```bash
# Generate 16:9 thumbnail image (requires THUMBNAIL_MODEL in .env)
uv run vg thumbnail --job-id <job-id>
uv run vg thumbnail --topic "How a Kalman filter works"

# Generate Markdown description with timestamps (uses CONTENT_MODEL or CODE_LLM_MODEL)
uv run vg description --job-id <job-id>
uv run vg description --topic "How a Kalman filter works"
```

## Artifacts directory

Each job directory (`artifacts/<job_id>/`) stores all stage outputs:

| Artifact | Stage | Description |
|---|---|---|
| `research.md` | `research` | Markdown research notes and technical explanation |
| `sources.json` | `research` | Grounded source references and citation URLs |
| `script.json` | `research` | Structured storyboard scenes, narration, and visual descriptions |
| `guidelines.txt` | `render` | (Optional) Custom animation styling guidelines |
| `animation.py` | `render` | Generated Manim Python scene code |
| `video_silent.mp4` | `render` | Rendered silent animation (1080p @ 30fps) |
| `render_report.json`| `render` | Validation checks and render diagnostic report |
| `voiceover.wav` | `voice` | Synthesized narration audio |
| `voice_report.json` | `voice` | Voiceover metrics (duration, speech detection) |
| `final.mp4` | `assemble` | Assembled, stream-validated explainer video |
| `thumbnail.png` | `thumbnail` | (Optional) 16:9 AI-generated video thumbnail |
| `description.md` | `description`| (Optional) YouTube description with timestamps and citations |

## Testing

```bash
uv run pytest
```

Unit and property-based tests mock all external calls and make zero paid API
requests. A single integration test renders a known-good local Manim scene end
to end; it is skipped automatically when FFmpeg is not available.
