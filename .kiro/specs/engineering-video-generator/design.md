# Design Document

## Overview

The VG is a minimal, single-process Python CLI that turns one topic string into a narrated technical explainer MP4. It runs a strictly ordered pipeline — Topic → Research → Manim code generation → test + silent render → **human video gate** → voiceover (TTS) → **human audio gate** → FFmpeg assembly → final validation — with all intermediate state persisted to a per-job directory so expensive stages can be resumed.

The design holds to the constraints in the requirements: no web server, database, workflow engine, agent framework, or scheduler (Introduction, Req 7.3). The whole application is four orchestratable modules plus a shared `models.py` support module, tests, config, and artifacts. Everything is driven from `main.py`, which contains orchestration only.

### Project structure

```
vg/
  main.py            # primary app file: CLI, gates, orchestration, assembly, validation
  research.py        # primary app file: research logic + LLMProvider interface
  render_video.py    # primary app file: codegen, sandbox render, media validation
  generate_voice.py  # primary app file: TTS synthesis + audio validation
  models.py          # shared support module: ALL data models (dataclasses + Pydantic)
  tests/             # support: unit + property + integration tests
  artifacts/         # support: per-job output directories
```

There are still **exactly four primary application files** (`main.py`, `research.py`, `render_video.py`, `generate_voice.py`). `models.py` is a shared *support* module — like `tests/` and `artifacts/` — not a fifth primary app file. It holds every concrete data model so the four primary files keep only logic, and it is imported by all four of them. The Protocol *interfaces* (`LLMProvider`, `TTSProvider`) may stay with their respective modules or also live in `models.py`; what is fixed is that all concrete **data models** live in `models.py`.

Two confirmed decisions shape this design:

1. **Research provider = the LLM's own web browsing via OpenRouter.** There is no separate search-API client. Research is performed by an OpenRouter model that can search the live web — either via the `:online` model suffix / `web` plugin (which appends search results and returns citation annotations) or a model with native browsing. The citation/annotation URLs returned by that call are the *only* URLs allowed into `sources.json` (Req 1.7). Because this capability is provider-dependent, the design mandates a **research connectivity self-test** that runs before any real research call and before paid work in `produce`/`research`/dry-run: it confirms the configured model actually performs web search and returns citations. If web search is unavailable or returns no citations, research stops and reports — the system never invents sources (Req 1.7, 1.8, 1.9).

2. **Sandbox = a plain restricted subprocess, not a container.** There are two *distinct* subprocess uses, and only one is a sandbox:
   - **Trusted system tooling** — `ffmpeg`/`ffprobe` invoked for assembly and media validation. These are first-party tools we invoke with argument lists (Req 7.6, 8.1).
   - **Untrusted generated code** — the Manim render (`python -m manim render ...`) executes animation code the LLM produced. This runs in the **restricted-subprocess sandbox**: scrubbed environment (secrets stripped, minimal allowlist like `PATH`), working directory confined to the job directory, a 300 s wall-clock timeout with process-group kill, no Docker socket, no network dependency (Req 3.2, 3.7, 3.9).

   Note: Manim itself shells out to FFmpeg internally during rendering, so FFmpeg must be on `PATH` for *both* the render sandbox and final assembly. FFmpeg is installed on this host, and its availability is still verified as a runtime precondition before any FFmpeg-dependent command (Req 12).

### Environment facts (verified, grounds the design)

| Component | Fact | Design consequence |
|---|---|---|
| Python | 3.13 | Target runtime; use `ast`/`py_compile` from stdlib for static checks |
| Manim | 0.22.0 | Hard version gate (Req 2.3); introspect at codegen time (Req 2.2) |
| OpenAI SDK | 3.29.0 | One client type, `base_url` → OpenRouter, for **both** LLM research and TTS |
| Pydantic | 2.14.1 | All structured data + settings validation |
| pydub | present | Audio decode / non-silence checks (Req 5.9) |
| FFmpeg | 9.0.2, on PATH | Runtime precondition check before any FFmpeg-dependent command (Req 12) |
| API key | not set | `OPENROUTER_API_KEY` must be provided via `.env` (Req 11) |

### Non-goals

No server, DB, queue, scheduler, agent framework, or multi-topic batch. One topic, end to end, is the target.

## Architecture

### Module responsibilities

The application is four primary files under `vg/`, mapped directly to the Glossary components, plus one shared support module (`models.py`):

| File | Component | Responsibility | Must NOT do |
|---|---|---|---|
| `main.py` | CLI | argparse commands `produce`/`research`/`render`/`voice`; owns both human gates; job-directory lifecycle; sequential orchestration; FFmpeg assembly; final validation; FFmpeg precondition check; config load + dry-run | No research, animation-gen, or TTS logic (Req 7.3); no data-model definitions |
| `research.py` | Research_Module | `research_topic`; OpenRouter web-browsing provider interface; research connectivity self-test; source ranking; Pydantic validation of Script/Sources | No orchestration, no CLI I/O; no data-model definitions |
| `render_video.py` | Render_Module | `generate_animation_code`; `test_and_render`; Manim version gate + API introspection; static checks; restricted-subprocess sandbox; repair loop (≤2); media validation via ffprobe | No gates, no assembly; no data-model definitions |
| `generate_voice.py` | Voice_Module | `generate_voiceover`; `review_voiceover`; TTSProvider over OpenRouter; audio validation | No assembly, no gate control flow; no data-model definitions |
| `models.py` | shared support module | ALL concrete data models — dataclasses and Pydantic models (`Scene`, `Script`, `Source`, `ResearchResult`, `RenderCheck`, `RenderResult`, `RenderReport`, `VoiceReport`, `Config`, `JobPaths`, and the small provider return types `ResearchConnectivity`, `LLMResearchResponse`, `Citation`, `GateOutcome`, `AssemblyResult`, `FinalValidation`); imported by all four primary files | No orchestration, research, codegen, TTS, or I/O logic |

`main.py` is the only module that prompts the human, decides gate outcomes, and advances the pipeline. The three worker modules are pure functions over inputs + config that read/write their own artifacts and return typed results. All four primary files import their types from `models.py`, which holds the data models and nothing else — the four app files keep only logic. The Protocol interfaces (`LLMProvider`, `TTSProvider`) may remain with their respective modules or also live in `models.py`; the concrete data models always live in `models.py`. This keeps orchestration separable (Req 7.3) and makes every worker unit-testable with mocked providers (Req 13.4).

### Produce pipeline and the two gates

```mermaid
flowchart TD
    A([produce --topic]) --> CFG[Load + validate config\nredact secrets]
    CFG --> PRE{FFmpeg on PATH?\n<=5s check}
    PRE -- no --> STOP1([Stop: FFmpeg prerequisite])
    PRE -- yes --> SELF{Research connectivity\nself-test: web search\nreturns citations?}
    SELF -- no --> STOP2([Stop: no web research])
    SELF -- yes --> JOB[Create Job_Directory\nartifacts/&lt;job_id&gt;/]
    JOB --> RES[research_topic\n-> research.md, sources.json, script.json]
    RES --> GEN[generate_animation_code\n-> animation.py]
    GEN --> REND[test_and_render\nstatic checks -> sandbox render\n-> video_silent.mp4, render_report.json]
    REND -- repair loop <=2 --> REND
    REND --> VGATE{{VIDEO GATE\nAPPROVE / REVISE / REJECT}}
    VGATE -- REVISE+feedback --> GEN
    VGATE -- REJECT / timeout / invalid --> STOP3([Stop: not approved\nartifacts preserved])
    VGATE -- APPROVE --> VOICE[generate_voiceover\n-> voiceover.wav, voice_report.json]
    VOICE --> AGATE{{AUDIO GATE\nAPPROVE / REVISE / REJECT\n<=3 cycles}}
    AGATE -- REVISE/REJECT --> VOICE
    AGATE -- exhausted / timeout / invalid --> STOP4([Stop: approval not obtained\naudio preserved])
    AGATE -- APPROVE --> SYNC{Duration diff\n<= Sync_Tolerance?}
    SYNC -- no --> STOP5([Stop: duration mismatch\nno truncation])
    SYNC -- yes --> ASM[FFmpeg assembly\n-> final.mp4]
    ASM --> FIN{Final validation\nvideo+audio streams, decodes, >0B}
    FIN -- fail --> STOP6([Stop: report failing check])
    FIN -- pass --> DONE([Print final.mp4 path + report])
```

The gates are hard synchronization points. The pipeline never advances past the video gate without an explicit `APPROVE`, and never invokes the Voice_Module while awaiting that decision (Req 4.3, 4.4). The same holds for the audio gate and FFmpeg assembly (Req 6.3, 6.4).

### Command topology

- `produce --topic` runs the full chain above in exact order (Req 7.4), stopping and preserving artifacts on any failure (Req 7.5).
- `research --topic` creates a job and runs only the research stage (self-test + `research_topic`).
- `render --job-id` resumes a job: reuses valid `research.md`/`sources.json`/`script.json`, then generates + renders (Req 10.5).
- `voice --job-id` resumes a job: reuses valid upstream artifacts, then voiceover.
- Resume stops with a specific message if a required upstream artifact is missing or invalid (Req 10.6).

### Cross-cutting checks and their ordering

Within any FFmpeg-dependent command, the order of early checks is: **config validation → FFmpeg precondition (≤5 s) → research connectivity self-test → job work**. FFmpeg is checked before "any other command processing" per Req 12.1; the connectivity self-test precedes paid research per the user decision and Req 11.2.

## Components and Interfaces

### Provider interfaces (swappable)

Providers are small abstractions so vendors can be swapped without touching pipeline logic (Req 5.6). Both are backed by the OpenAI SDK pointed at OpenRouter.

```python
# research.py
class LLMProvider(Protocol):
    def connectivity_check(self) -> ResearchConnectivity:
        """Issue a minimal web-search probe; confirm the model returns
        at least one citation annotation. Used as the research self-test
        before any paid research call and during dry-run."""

    def research(self, topic: str, timeout_s: int) -> LLMResearchResponse:
        """Run a web-grounded research call (`:online`/web plugin or native
        browsing). Returns generated text PLUS the citation URLs the model
        actually cited. Only these URLs may enter sources.json (Req 1.7)."""


# The data models below (ResearchConnectivity, LLMResearchResponse, Citation)
# live in models.py and are imported here; the Protocol may stay in research.py
# or also move to models.py.

@dataclass
class ResearchConnectivity:            # result of the research self-test
    web_search_available: bool        # whether the model performed web search
    citations_returned: int           # must be >= 1 to pass
    detail: str                       # human-readable explanation

@dataclass
class LLMResearchResponse:             # one web-grounded research call result
    content: str                      # model's research prose
    citations: list[Citation]         # URL + title from annotations

@dataclass
class Citation:                        # a single cited URL from annotations
    url: str                          # cited URL (only these enter sources.json)
    title: str                        # citation title
```

```python
# generate_voice.py
class TTSProvider(Protocol):
    def synthesize(self, text: str, model: str, voice: str,
                   timeout_s: int) -> bytes:
        """Return raw audio bytes for `text` spoken verbatim. Vendor-neutral
        (ElevenLabs via OpenRouter here) so the Voice_Module is not bound to
        any single library (Req 5.6)."""
```

A concrete `OpenRouterLLMProvider` and `OpenRouterTTSProvider` implement these using one shared OpenAI client (`base_url=OPENROUTER_BASE_URL`, `api_key=OPENROUTER_API_KEY`). Tests supply fakes implementing the same Protocols so the suite makes zero paid calls (Req 13.4), and any unmocked construction of the real client in a test is made to fail (Req 13.5).

### Research_Module (`research.py`)

```python
def research_topic(topic: str, output_dir: Path,
                   provider: LLMProvider, config: Config) -> ResearchResult
```

Flow:
1. Validate `topic` has 1–500 non-whitespace characters, else stop with an input-validation error and write nothing (Req 1.1, 1.2).
2. Run `provider.connectivity_check()`; if web search is unavailable or zero citations, stop and report — do not proceed to a research call (Req 1.9, user decision).
3. Call `provider.research(topic, ...)`; collect prose + citations. If no provider result, stop and report (Req 1.9).
4. **Rank sources** so official docs and peer-reviewed papers are retained over other references (Req 1.3) — a scoring function on URL host/patterns + title cues; selection keeps the highest-ranked.
5. Build `Script` (≥1 Scene; each Scene fully populated) and the `Source` list from citations only (Req 1.5, 1.7).
6. Every Scene `source_ids` references an existing `Source.id`; if any technical claim cannot be tied to a provider source, stop and report the unsupported claim (Req 1.6, 1.8).
7. Validate the whole `ResearchResult` through Pydantic; on failure stop and report (Req 1.10).
8. Only after full validation, write `research.md`, `sources.json`, `script.json` atomically; if the directory is not writable, stop and report without partial files (Req 1.4, 1.11).

Writes are "validate-then-write": nothing hits disk until the structured result is valid, satisfying every "without writing …" clause in Req 1.

### Render_Module (`render_video.py`)

```python
def generate_animation_code(research: ResearchResult, output_dir: Path,
                            provider: LLMProvider, config: Config) -> Path
def test_and_render(animation_path: Path, output_dir: Path,
                    config: Config) -> RenderResult
```

`generate_animation_code`:
1. Query installed Manim version; if not exactly `0.22.0`, abort with detected-vs-expected error, no `animation.py` written (Req 2.3).
2. Introspect the installed `manim` module (names from `dir(manim)` / `manim.__all__`) and pass that **API surface** to the LLM prompt so generated imports and symbols exist in the installed version (Req 2.2).
3. Generate code derived only from the approved research + storyboard; no new technical claims (Req 2.1, 2.6).
4. Verify `output_dir` exists and is writable before writing; save `animation.py`, return its absolute path (Req 2.4, 2.5).

`test_and_render` (repair loop, max 3 total attempts = 1 + 2 repairs):
1. **Static checks** within 30 s: `ast.parse` + `py_compile`, plus a light symbol check against the introspected API surface (Req 3.1).
2. On pass, execute in the **restricted-subprocess sandbox** → render `video_silent.mp4` (Req 3.2, 3.3).
3. **Media validation via ffprobe**: file exists, decodes as video, resolution exact (0 px), fps within 0.1, duration within 0.5 s; each recorded as pass/fail in `render_report.json` (Req 3.4, 3.8).
4. On static-check or render failure, capture stderr, feed it back to the LLM for a repair, retry — at most 2 repairs (Req 3.5).
5. On a 300 s sandbox timeout, terminate the process group and record a timeout failure (Req 3.9).
6. When repairs are exhausted without a valid video, return a `RenderResult` recording failed phase, error description, attempt count (Req 3.6).

### Voice_Module (`generate_voice.py`)

```python
def generate_voiceover(script: Script, output_dir: Path,
                       provider: TTSProvider, config: Config) -> Path
def review_voiceover(audio_path: Path) -> bool  # exposes path for the CLI gate
```

Flow:
1. Read narration from the approved `Script`; if empty/missing, abort, skip writing `voiceover.wav`, record missing-narration failure in `voice_report.json` (Req 5.1, 5.2).
2. Require TTS provider/model/voice to be present; if any missing, abort and record the specific missing setting (Req 5.5).
3. Concatenate scene narration in order and synthesize **verbatim** — character-for-character, no insert/delete/substitute (Req 5.3). The exact text submitted is recorded for traceability.
4. Call `provider.synthesize(...)` with a 120 s budget; on failure/no audio, abort and record provider failure (Req 5.4, 5.7).
5. Save `voiceover.wav`; validate exists + decodes + ≥0.5 s non-silent speech (pydub/ffprobe). Record results; retain partial output on validation failure (Req 5.8, 5.9, 5.10).

`review_voiceover(audio_path)` exposes the path to the CLI gate within 2 s of validation (Req 6.1). The approval *decision* is owned by `main.py`, not the module.

### CLI (`main.py`)

Owns argparse subcommands and the two gates. Key orchestration helpers:

```python
def run_produce(topic: str, config: Config) -> int
def run_research(topic: str, config: Config) -> int
def run_render(job_id: str, config: Config) -> int
def run_voice(job_id: str, config: Config) -> int

def prompt_gate(prompt: str, timeout_s: int) -> GateOutcome   # normalize + classify
def check_ffmpeg_available(timeout_s: int = 5) -> bool        # Req 12
def assemble(job: JobPaths, sync_tolerance_s: float) -> AssemblyResult  # Req 8
def validate_final(path: Path, timeout_s: int = 60) -> FinalValidation   # Req 9
```

The return types `GateOutcome`, `AssemblyResult`, and `FinalValidation` are data models defined in `models.py` and imported here (the CLI holds orchestration logic only):

```python
# defined in models.py, imported by main.py
@dataclass
class GateOutcome:                     # classified result of a human gate
    decision: str                     # "APPROVE" | "REVISE" | "REJECT" | "INVALID" | "TIMEOUT"
    feedback: str | None              # optional REVISE feedback (video gate)

@dataclass
class AssemblyResult:                  # outcome of FFmpeg assembly
    success: bool                     # whether final.mp4 was produced
    output_path: Path | None          # final.mp4 if produced
    detail: str | None                # failure/mismatch description

@dataclass
class FinalValidation:                 # outcome of final.mp4 validation
    success: bool                     # whether all checks passed
    has_video_stream: bool            # >= 1 video stream present
    has_audio_stream: bool            # >= 1 audio stream present
    detail: str | None                # failing-check description
```

Argparse rejects missing/empty `--topic`/`--job-id` before any job directory is created (Req 7.2). All external invocations use argument lists; generated code is never passed as a shell string (Req 7.6).

### Human gate behavior

Both gates share one normalization + classification routine:

- Trim leading/trailing whitespace, uppercase-compare against `APPROVE`/`REVISE`/`REJECT` (Req 4.2, 6.2).
- Timeout, empty input, and unrecognized values are **never** treated as approval (Req 4.8, 4.9, 6.6).
- Video gate: `REVISE` without feedback re-prompts without regenerating; `REVISE` with 1–2000 chars records feedback and regenerates animation; `REJECT`/timeout/invalid stop or re-request as specified; 300 s timeout (Req 4.5–4.9).
- Audio gate: `REVISE`/`REJECT` regenerate, up to 3 cycles; exhaustion stops with an "approval not obtained" error while preserving the latest audio; 120 s timeout (Req 6.5, 6.6, 6.7).
- **Re-approval on change**: if a regenerated artifact changes content that was previously approved, the CLI requests approval again before proceeding (Req 7.9).

## Data Models

All concrete data models below live in the shared `models.py` module and are imported by `main.py`, `research.py`, `render_video.py`, and `generate_voice.py`. The four primary app files hold logic only; `models.py` holds types only.

**Commenting style**: each model and each field carries a brief inline comment — one short phrase saying what it is. This is intentionally light: short `# ...` notes, not heavy docstrings or verbose documentation. The existing inline comments on the Pydantic fields show the intended style; keep every model and its key fields annotated that concisely.

All Pydantic models use v2 (`model_config = ConfigDict(extra="forbid")` to reject stray fields).

```python
class Scene(BaseModel):                # one storyboard beat of the explainer
    scene_id: str                      # stable, unique within a Script
    title: str                         # short scene heading
    narration: str                     # spoken verbatim by TTS (Req 5.3)
    visual_description: str            # what the animation shows
    technical_claims: list[str]        # each must be source-backed (Req 1.8)
    source_ids: list[str] = Field(min_length=1)   # Req 1.6

class Script(BaseModel):               # ordered storyboard for one video
    scenes: list[Scene] = Field(min_length=1)     # ordered; Req 1.5

class Source(BaseModel):               # a cited research reference
    id: str                            # referenced by Scene.source_ids
    url: HttpUrl                        # must come from provider citations (Req 1.7)
    title: str                         # human-readable source title
    claims_supported: list[str]        # claims this source backs

class ResearchResult(BaseModel):       # full research output for a topic
    research_md: str                   # persisted to research.md
    sources: list[Source] = Field(min_length=1)   # cited sources
    script: Script                     # derived storyboard
    # cross-field validation: every Scene.source_ids entry resolves to a
    # Source.id, and every Source.url appeared in provider citations (Req 1.6, 1.7)

class RenderCheck(BaseModel):          # one media-validation measurement
    name: str                          # e.g. "resolution", "fps", "duration"
    passed: bool                       # whether this check passed
    expected: str                      # expected value
    measured: str                      # actual measured value

class RenderResult(BaseModel):         # outcome of test_and_render
    success: bool                      # overall render success
    output_path: Path | None           # video_silent.mp4 if produced
    checks: list[RenderCheck]          # persisted into render_report.json (Req 3.4)
    attempts: int                      # 1..3 (Req 3.5, 3.6)
    failed_phase: str | None           # "static" | "render" | "validation" | "timeout"
    error_detail: str | None           # description of the failure

class RenderReport(BaseModel):         # render_report.json on disk
    success: bool                      # overall render success
    attempts: int                      # attempts made (1..3)
    checks: list[RenderCheck]          # per-check results
    failed_phase: str | None           # phase that failed, if any
    error_detail: str | None           # failure description

class VoiceReport(BaseModel):          # voice_report.json on disk
    success: bool                      # overall voiceover success
    failure_kind: str | None           # "missing_narration" | "config" | "provider" | "audio_validation"
    detail: str | None                 # failure description
    audio_path: Path | None            # voiceover.wav if produced
    non_silent_seconds: float | None   # measured non-silent speech length
    narration_chars: int | None        # length of verbatim text submitted
```

### Config model (Req 11)

Pydantic Settings loaded from environment / `.env`. Every value from Req 11.1 is listed with type, default, and bounds. Secrets never print — a redacting `__repr__`/log filter substitutes a fixed marker.

```python
class Config(BaseSettings):                       # all runtime settings (Req 11)
    # --- providers / secrets ---
    openrouter_api_key: SecretStr                 # required; redacted (Req 11.5)
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_provider: str = "openrouter"
    llm_model: str                                # web-search capable (e.g. "...:online")
    research_provider: str = "openrouter-web"     # the model's own browsing
    tts_provider: str                             # Req 5.5
    tts_model: str
    tts_voice: str
    # --- render settings ---
    render_width: int = 1920
    render_height: int = 1080
    render_fps: float = 30.0
    # --- io ---
    output_dir: Path = Path("artifacts")
    # --- timeouts / retries (validated bounds) ---
    api_timeout_s: int = Field(60, ge=1, le=600)  # Req 11.4
    retry_limit: int = Field(2, ge=0, le=10)      # Req 11.4
    # --- assembly ---
    sync_tolerance_s: float = 2.0                 # Req 8.6
    # --- mode ---
    dry_run: bool = False

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
```

Validation behavior:
- Before any paid API call, required stage values are checked present + non-empty; missing values are reported by name without making the call (Req 11.2, 11.3). TTS stage additionally checks provider/model/voice (Req 5.5).
- Out-of-range `api_timeout_s` or `retry_limit` stop with the offending name, no paid call (Req 11.4).
- **Secret redaction**: `SecretStr` plus a log filter replace any secret with a fixed marker (e.g. `***REDACTED***`) in all output (Req 11.5).
- **Dry-run**: validate config, run the FFmpeg precondition and research connectivity self-test, print the ordered planned stages, and exit — no paid calls, no generated-code execution. Config failure in dry-run reports failing names and exits non-zero (Req 11.6, 11.7).

### Artifact / Job model (Req 10)

```python
@dataclass
class JobPaths:                 # resolved artifact paths for one job
    root: Path          # artifacts/<job_id>/
    research_md: Path; sources_json: Path; script_json: Path   # research stage
    animation_py: Path; video_silent: Path; render_report: Path   # render stage
    voiceover_wav: Path; voice_report: Path; final_mp4: Path   # voice + assembly
```

- **Job_Id scheme**: `"<UTC-timestamp>-<topic-slug>"` (e.g. `20250514T101233Z-tcp-congestion-control`); timestamp guarantees uniqueness and ordering, the slug makes directories human-scannable. `produce`/`research` mint a new id; `render`/`voice` take `--job-id`.
- **Layout**: all nine artifacts (Req 10.2) live directly under `artifacts/<job_id>/`.
- **Valid artifact** (Req 10.3): exists, non-empty, parseable in its declared format — JSON parses as JSON (and validates against its Pydantic model), media files decode via ffprobe.
- **Write-before-expensive**: available intermediate artifacts are flushed before each expensive operation begins (Req 10.4).
- **Resume** (`render`/`voice --job-id`): reuse existing valid artifacts rather than regenerate (Req 10.5); if a required upstream artifact is missing/invalid, stop and report the specific artifact, preserving what exists (Req 10.6).

### Restricted-subprocess sandbox (Req 3.2, 3.7, 3.9)

The sandbox executes the untrusted Manim render as a child process. It is a hardened `subprocess` call, not a container:

- **Command**: `[sys.executable, "-m", "manim", "render", "-ql"/config-quality, animation_py, SceneName]` — a fixed argument list; the generated file is referenced by path and never interpolated into a shell string (Req 7.6).
- **Scrubbed environment**: build `env` from scratch with a minimal allowlist (`PATH`, and the few vars Manim/FFmpeg need to find binaries). All `OPENROUTER_API_KEY` and any other secrets are excluded (Req 3.7). FFmpeg must be on the passed `PATH` because Manim invokes it internally.
- **CWD confinement**: `cwd=job.root`; Manim output is confined to the job directory. No unrestricted filesystem access is granted (Req 3.7).
- **Timeout + process-group kill**: launched with `start_new_session=True` (own process group); a 300 s wall-clock timeout; on expiry, kill the whole group (SIGTERM→SIGKILL) so Manim's internal FFmpeg child dies too, then record a timeout failure (Req 3.9).
- **No Docker socket**: nothing mounts or references `/var/run/docker.sock` (Req 3.7).
- **No network need**: rendering requires no network; the scrubbed env carries no credentials to reach any paid service.
- **Capture for repair**: `stdout`/`stderr` are captured (`capture_output=True`); stderr feeds the repair loop (Req 3.5).

### Code generation + repair loop (Req 2, 3.5)

1. **Ground the prompt** with the installed Manim 0.22.0 API surface via introspection, so the model only emits symbols that exist (Req 2.2) and the version gate stays honest (Req 2.3).
2. **Static checks**: `ast.parse` → `py_compile`; optional light symbol check against the introspected names. Must finish within 30 s (Req 3.1).
3. **Render** in the sandbox.
4. On any static-check or render failure, send the captured stderr back to the LLM with the original code for a focused repair; re-run from static checks. **At most 2 repairs** (3 attempts total) (Req 3.5).
5. On exhaustion, return a `RenderResult` with the failed phase, description, and attempt count (Req 3.6).

### Media validation (ffprobe) and audio validation (Req 3.4, 5.9, 9)

- **Silent video** (`video_silent.mp4`): ffprobe JSON → exists, decodes, resolution exact (0 px delta), fps within 0.1, duration within 0.5 s; each recorded in `render_report.json` with measured vs expected (Req 3.4, 3.8).
- **Audio** (`voiceover.wav`): decode via pydub/ffprobe; require ≥0.5 s of non-silent speech (RMS/non-silence detection); record in `voice_report.json` (Req 5.9, 5.10).
- **Final** (`final.mp4`): exists + >0 bytes; decodes; ≥1 video stream and ≥1 audio stream; all checks complete within 60 s even for files up to 2 GB (ffprobe reads metadata, not full decode) (Req 9.1, 9.2, 9.3, 9.5).

### FFmpeg assembly (Req 8)

- **Precondition** first: FFmpeg resolvable on `PATH` within 5 s, else terminate before any assembly work with a "FFmpeg must be installed" message; a check that does not complete in 5 s is treated as unavailable (Req 12).
- **Duration sync**: measure narration (`voiceover.wav`) vs video (`video_silent.mp4`) durations; proceed only if the difference ≤ `sync_tolerance_s` (default 2.0, configurable). If it exceeds tolerance, stop and report the mismatch **without truncating** narration (Req 8.4, 8.5, 8.6).
- **Command shape** (argument list, no shell):
  ```
  ffmpeg -i video_silent.mp4 -i voiceover.wav \
         -c:v copy -c:a aac -map 0:v:0 -map 1:a:0 \
         -shortest? NO (no silent cut) ... final.mp4
  ```
  `-c:v copy` preserves source resolution and frame rate exactly (Req 8.2); audio is not retimed/stretched by default (Req 8.3); narration is never silently cut (Req 8.6 — the sync gate, not `-shortest`, governs length).
- **Failure handling**: non-zero FFmpeg exit → stop, report, preserve inputs, do not report success (Req 8.7). Success → write `final.mp4` (Req 8.8), then run final validation (Req 9).

## Error Handling

Every failure class **stops the pipeline, preserves existing artifacts, and reports a specific indication** (Req 7.5). "Validate-then-write" ensures stages that must "not write" produce no partial files.

| Failure class | Trigger | Behavior | Artifact state | Req |
|---|---|---|---|---|
| Invalid topic | <1 or >500 non-ws chars | stop, input-validation error | no research files | 1.2 |
| No web research capability | self-test: no search / 0 citations | stop before research call | nothing written | 1.9, decision |
| Unsupported claim | claim has no provider source | stop, name the claim | no research files | 1.8 |
| Research provider failure | no result for topic | stop, report | no research files | 1.9 |
| Script Pydantic failure | validation error | stop, report | no research files | 1.10 |
| Output dir not writable | write fails | stop, report | no partial files | 1.11 |
| Wrong Manim version | ≠ 0.22.0 | abort, detected vs expected | no animation.py | 2.3 |
| Static-check / render failure | repairs exhausted | RenderResult: phase+detail+attempts | report preserved | 3.5, 3.6 |
| Sandbox timeout | >300 s | kill group, record timeout | render_report preserved | 3.9 |
| Video not approved | REJECT/timeout/invalid | stop/re-request, no voice | artifacts preserved | 4.7–4.9 |
| Missing narration | empty script text | abort, record | no voiceover.wav | 5.2 |
| TTS config missing | provider/model/voice unset | abort, name setting | no voiceover.wav | 5.5 |
| TTS provider failure | fail / no audio in 120 s | abort, record | no voiceover.wav | 5.7 |
| Audio validation fail | missing/non-decode/silent | record, retain partial | partial retained | 5.10 |
| Audio approval exhausted | 3 cycles, no APPROVE | stop, no assembly | latest audio preserved | 6.7 |
| Duration mismatch | diff > Sync_Tolerance | stop, no truncation | inputs preserved | 8.6 |
| FFmpeg assembly fail | non-zero exit | stop, no success | inputs preserved | 8.7 |
| Final validation fail | missing stream / no decode | stop ≤60 s, name check | no success | 9.3 |
| FFmpeg absent | not on PATH / >5 s | terminate before assembly | — | 12.2, 12.3 |
| Missing resume artifact | invalid upstream | stop, name artifact | existing preserved | 10.6 |
| Config out of range | timeout/retry bounds | stop, name value | no paid call | 11.4 |

## Correctness Properties

_A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees._

These properties target the pure-logic layer (validation, normalization, referential integrity, bounded retries, decision predicates). External I/O (OpenRouter, FFmpeg) is exercised by mocked unit tests and the integration test, not by property tests. After reflection, overlapping gate properties were merged (positive classification is the complement of the never-approve safety invariant), and the three media-validation decisions were kept separate because they govern different artifacts.

### Property 1: Topic validation respects the non-whitespace length bounds

_For any_ string, `research_topic` accepts it (and may proceed) if and only if it contains between 1 and 500 non-whitespace characters inclusive; for every rejected topic, none of `research.md`, `sources.json`, or `script.json` is written.

**Validates: Requirements 1.2**

### Property 2: Scene source_ids always resolve to existing sources

_For any_ `ResearchResult` the module produces, every `source_id` in every Scene resolves to the `id` of a `Source` present in `sources.json`, and a `ResearchResult` whose Scene references an unknown id is rejected.

**Validates: Requirements 1.6**

### Property 3: Sources never contain a URL the provider did not cite

_For any_ set of provider citation URLs and any `ResearchResult` built from them, every `Source.url` in `sources.json` is a member of that citation set; a URL absent from the provider citations is never admitted.

**Validates: Requirements 1.7**

### Property 4: Source ranking retains official docs and papers over other references

_For any_ candidate source list containing at least one official-documentation or peer-reviewed-paper source and at least one other reference, the ranking retains the official/paper source over the other when selecting.

**Validates: Requirements 1.3**

### Property 5: Static symbol check passes exactly when all referenced Manim symbols exist

_For any_ generated animation code, the static symbol check passes if and only if every referenced `manim` symbol is present in the introspected API surface of the installed Manim 0.22.0.

**Validates: Requirements 2.2**

### Property 6: Media (video) validation matches the tolerance rule and records every check

_For any_ expected and measured (resolution, fps, duration), the silent-video validation passes if and only if the resolution difference is 0 pixels, the fps difference is within 0.1, and the duration difference is within 0.5 seconds; and a pass/fail `RenderCheck` is recorded for each of the three.

**Validates: Requirements 3.4, 3.8**

### Property 7: Render attempts never exceed three and record the attempt count

_For any_ sequence of render outcomes, `test_and_render` performs at most 3 attempts (1 initial + ≤2 repairs); if a valid video appears on attempt k ≤ 3 it stops at k, and on exhaustion the returned `RenderResult` records the failed phase and the exact attempt count.

**Validates: Requirements 3.5, 3.6**

### Property 8: The sandbox environment never carries secrets

_For any_ configuration containing arbitrary secret values, the environment passed to the render subprocess excludes every secret and contains only the fixed allowlist (e.g. `PATH`).

**Validates: Requirements 3.7**

### Property 9: Gate normalization approves only exact APPROVE variants

_For any_ input string, the gate classifies it as `APPROVE` if and only if trimming and case-folding yields exactly `APPROVE`; every other input (including empty, whitespace, unrecognized values, and the timeout sentinel) classifies as not-approved and never advances the pipeline.

**Validates: Requirements 4.2, 4.8, 4.9, 6.2, 6.6**

### Property 10: The audio gate never regenerates more than three cycles and preserves audio on exhaustion

_For any_ sequence of non-APPROVE audio decisions, the regeneration cycle count never exceeds 3; on exhaustion the gate returns a not-approved error without invoking assembly and the most recently generated audio file is preserved.

**Validates: Requirements 6.5, 6.7**

### Property 11: Narration is submitted to TTS verbatim

_For any_ approved `Script`, the text passed to `TTSProvider.synthesize` equals the ordered concatenation of the scenes' narration character-for-character, with no insertions, deletions, or substitutions.

**Validates: Requirements 5.3**

### Property 12: Audio validity matches the decode-and-non-silence rule

_For any_ (decodes, non-silent-seconds) pair, the audio validation reports valid if and only if the audio decodes and contains at least 0.5 seconds of non-silent speech.

**Validates: Requirements 5.9**

### Property 13: Duration-sync decision matches the tolerance

_For any_ narration duration, video duration, and `Sync_Tolerance`, assembly proceeds if and only if the absolute difference is within the tolerance; when it exceeds the tolerance the pipeline stops and no narration-truncation action is taken.

**Validates: Requirements 8.5, 8.6**

### Property 14: Reported final success implies a playable file with both streams

_For any_ probe result, final validation reports success if and only if `final.mp4` exists, is larger than 0 bytes, decodes, and has at least one video stream and at least one audio stream; therefore a reported success always implies both streams are present.

**Validates: Requirements 9.2, 9.3**

### Property 15: Artifact validity matches the exists-nonempty-parseable rule

_For any_ artifact state, `is_valid` is true if and only if the artifact exists, is non-empty, and parses in its declared format (JSON parses as JSON, media decodes).

**Validates: Requirements 10.3**

### Property 16: Resume reuses valid artifacts and stops on the first invalid upstream

_For any_ combination of upstream-artifact validity states, resume reuses (never regenerates) every valid artifact and, if any required upstream artifact is missing or invalid, stops and names that specific artifact while preserving existing artifacts.

**Validates: Requirements 10.5, 10.6**

### Property 17: Config bounds and required-value validation gate every paid call

_For any_ configuration, validation passes only when `api_timeout_s` is within 1–600 and `retry_limit` is within 0–10 and every required stage value is present and non-empty; otherwise it stops, names every offending or missing value, and makes no paid API call.

**Validates: Requirements 11.3, 11.4**

### Property 18: Secrets never appear in log output

_For any_ secret value, rendering any log line or `Config` representation never contains the raw secret substring and substitutes the fixed redaction marker instead.

**Validates: Requirements 11.5**

### Property 19: Re-approval is required exactly when approved content changes

_For any_ pair of (previously approved content, regenerated content), the CLI requests approval again before proceeding if and only if the regenerated content differs from the approved content.

**Validates: Requirements 7.9**

### Property 20: Subprocess invocations always use argument lists, never a shell string

_For any_ external invocation in the render and assembly paths, the call uses an argument list with the shell disabled; the untrusted generated code path is never concatenated into a shell command string.

**Validates: Requirements 7.6**

## Testing Strategy

### Approach

Two complementary layers, as required:

- **Unit tests** cover each discrete failure/approval path with mocked providers (Req 13.1–13.5).
- **Property-based tests** cover the universal invariants in the Correctness Properties section (pure-logic layer).
- **One integration test** renders a known-good local Manim example end to end (Req 13.6).

### Mocking external calls (Req 13.4, 13.5)

- `LLMProvider` and `TTSProvider` are Protocols; tests inject fakes that return canned research/citations and canned audio bytes. No test constructs the real OpenRouter client.
- A session-scoped autouse fixture patches the OpenAI client constructor to raise if invoked, so **any unmocked external call fails the suite** (Req 13.5).
- `subprocess.run` for Manim/FFmpeg and `ffprobe` are patched in unit tests to simulate: clean render, non-zero exit (render + FFmpeg assembly failure), `TimeoutExpired` (sandbox timeout), missing output file, and corrupt/non-decoding output. ffprobe JSON fixtures simulate resolution/fps/duration/stream-presence results.

### Required unit paths (Req 13.1–13.3)

Invalid research output; invalid Script output; missing source URLs (URL not in citations); invalid generated Python (static-check fail); render subprocess failure; render subprocess timeout; missing video output; corrupt video output; video approval; video rejection; voiceover approval; voiceover rejection; audio/video duration mismatch; FFmpeg assembly failure; correct resume behavior. Each asserts (a) an observable error indication and (b) the expected artifact state (not written vs preserved); approval/rejection tests assert the proceed-vs-stop branch. Every test is deterministic.

### Property-based tests

- Use **Hypothesis** (the standard Python PBT library) — not hand-rolled generators.
- Each property runs **≥100 iterations**.
- Each test is tagged with a comment: **Feature: engineering-video-generator, Property N: <text>**.
- Each correctness property is implemented by a **single** property-based test.
- Generators cover edge cases: whitespace-only topics, Unicode narration, boundary lengths (1/500 chars), empty vs populated source lists.

### Integration test (Req 13.6)

A checked-in minimal Manim scene (known-good, offline) renders through the real sandbox + ffprobe within 300 s; asserts a non-corrupt `video_silent.mp4`. FFmpeg must be installed for this test; it is skipped with a clear reason if FFmpeg is ever absent, keeping unit runs green.

### Pre-flight tests to run before building

Before implementing the pipeline, run two tiny checks the user asked for:

1. **OpenRouter web-browsing probe** — a short script that issues one web-grounded call (`:online`/web plugin or native-browsing model) and prints the returned citation annotations. This confirms the configured model actually performs web search and returns citations; it is the manual precursor to the automated research connectivity self-test and de-risks the entire research design (Req 1.7, 1.9).
2. **FFmpeg install confirmation** — `ffmpeg -version` / `ffprobe -version` on PATH, confirming the Req 12 prerequisite is satisfied before relying on assembly, media validation, and Manim's internal FFmpeg use.
