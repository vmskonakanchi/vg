# VG — Engineering Video Generator

VG is a minimal Python command-line tool that turns a single topic string into
a narrated technical explainer MP4. It runs a strictly ordered pipeline:

Topic → Research → Manim animation code generation → test + silent render →
**human video approval** → voiceover (TTS) → **human audio approval** →
FFmpeg assembly → final validation → `final.mp4`.

Two mandatory human gates exist: you must approve the silent video before any
voiceover is generated, and you must approve the audio before assembly.

## Requirements

- Python 3.13 or later
- [`uv`](https://docs.astral.sh/uv/) for dependency and environment management
- Manim 0.22.0 (pinned; the renderer enforces this exact version)
- An OpenRouter API key (used for both LLM research and TTS via the OpenAI SDK)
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

```bash
uv run vg produce --topic "How a Kalman filter works"
uv run vg research --topic "How a Kalman filter works"
uv run vg render  --job-id <job-id>
uv run vg voice   --job-id <job-id>
```

Each run writes all intermediate artifacts under `artifacts/<job_id>/`, so
expensive stages can be inspected and resumed.

## Testing

```bash
uv run pytest
```

Unit and property-based tests mock all external calls and make zero paid API
requests. A single integration test renders a known-good local Manim scene end
to end; it is skipped automatically when FFmpeg is not available.
