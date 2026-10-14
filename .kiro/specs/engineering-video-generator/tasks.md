# Implementation Plan: Engineering Video Generator (VG)

## Overview

This plan builds the VG command-line tool incrementally in Python 3.13, test-first. We start with the shared `models.py` data layer (every dataclass, Pydantic model, and `Config`), then build the three worker modules (`research.py`, `render_video.py`, `generate_voice.py`) behind their provider Protocols, then the `main.py` CLI that orchestrates the pipeline and owns both human gates, assembly, and final validation. Property-based tests (Hypothesis, ≥100 iterations, one test per correctness property) and pytest failure/approval-path coverage are woven in next to the code they exercise so each step validates before the next builds on it. Every external call goes through a fake provider or a patched subprocess, so the unit suite makes zero paid API calls. A single integration test renders a known-good local Manim scene end to end.

All code examples and implementation use **Python** (the design fixes Python 3.13, Pydantic 2, Hypothesis, pydub, Manim 0.22.0, and the OpenAI SDK pointed at OpenRouter).

## Tasks

- [x] 1. Set up project scaffolding and dependencies
  - Create the `vg/` directory with empty `main.py`, `research.py`, `render_video.py`, `generate_voice.py`, `models.py`, and a `tests/` package (`tests/__init__.py`, `conftest.py`).
  - Declare dependencies in `pyproject.toml` (Manim 0.22.0, OpenAI SDK 3.29.0, Pydantic 2.14.1, pydub, Hypothesis, pytest) and install with `uv` (`uv add` / `uv sync`), which auto-generates the `uv.lock` lockfile.
  - Create `.env.example` documenting every environment variable from Requirement 11.1 (LLM provider/model, research provider, TTS provider/model/voice, render resolution/fps, output dir, API timeout, retry limit, sync tolerance, dry-run, `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`).
  - Create `README.md` with setup instructions using `uv` (e.g. `uv sync`), a note that FFmpeg must be on PATH (installed and verified at runtime), and the two pre-flight checks (OpenRouter web-browsing probe, `ffmpeg`/`ffprobe -version`).
  - Create the `artifacts/` directory (with a `.gitkeep`).
  - _Requirements: 11.1, 12.2_

- [x] 2. Build the shared data model layer in `models.py`
  - [x] 2.1 Implement research + script Pydantic models
    - Add `Scene`, `Script`, `Source`, and `ResearchResult` with v2 `ConfigDict(extra="forbid")`, `min_length` constraints (`Script.scenes` ≥1, `Scene.source_ids` ≥1), and brief one-phrase inline comments per model/field.
    - Add cross-field validation on `ResearchResult`: every `Scene.source_ids` entry resolves to an existing `Source.id`.
    - _Requirements: 1.5, 1.6, 1.7_

  - [x] 2.2 Write property test for Scene source_ids referential integrity
    - **Property 2: Scene source_ids always resolve to existing sources**
    - **Validates: Requirements 1.6**
    - Tag: `Feature: engineering-video-generator, Property 2`; Hypothesis, ≥100 iterations.

  - [x] 2.3 Implement render + voice report models
    - Add `RenderCheck`, `RenderResult`, `RenderReport`, and `VoiceReport` Pydantic models with inline comments matching the design.
    - _Requirements: 3.4, 3.6, 5.8, 5.10_

  - [x] 2.4 Implement provider return types and gate/assembly/validation result models
    - Add dataclasses `ResearchConnectivity`, `LLMResearchResponse`, `Citation`, `GateOutcome`, `AssemblyResult`, `FinalValidation`, and `JobPaths`.
    - _Requirements: 1.9, 4.2, 8.1, 9.2, 10.1_

  - [x] 2.5 Implement the `Config` settings model with validation and redaction
    - Add `Config(BaseSettings)` with every Req 11.1 field, bounds `api_timeout_s` 1–600 and `retry_limit` 0–10, `openrouter_api_key: SecretStr`, defaults for render size/fps/sync tolerance, and `.env` loading.
    - Add required-stage validation helpers that report missing/empty values by name, and a log filter / `__repr__` that substitutes a fixed redaction marker for secrets.
    - _Requirements: 11.2, 11.3, 11.4, 11.5_

  - [x] 2.6 Write property test for config bounds and required-value validation
    - **Property 17: Config bounds and required-value validation gate every paid call**
    - **Validates: Requirements 11.3, 11.4**
    - Tag: `Feature: engineering-video-generator, Property 17`; Hypothesis, ≥100 iterations.

  - [x] 2.7 Write property test for secret redaction
    - **Property 18: Secrets never appear in log output**
    - **Validates: Requirements 11.5**
    - Tag: `Feature: engineering-video-generator, Property 18`; Hypothesis, ≥100 iterations over arbitrary secret values.

- [x] 3. Checkpoint - Ensure all model tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 4. Implement job directory, artifact validity, and resume logic
  - [x] 4.1 Implement Job_Id minting and `JobPaths` resolution
    - Add a helper that mints `"<UTC-timestamp>-<topic-slug>"` ids and resolves all nine artifact paths under `artifacts/<job_id>/`.
    - _Requirements: 10.1, 10.2_

  - [x] 4.2 Implement artifact validity and resume reuse
    - Add `is_valid(artifact)` (exists, non-empty, parses in declared format; JSON validates against its Pydantic model, media decodes via ffprobe) and a resume helper that reuses valid artifacts and stops naming the first missing/invalid upstream artifact while preserving existing ones.
    - _Requirements: 10.3, 10.4, 10.5, 10.6_

  - [x] 4.3 Write property test for artifact validity rule
    - **Property 15: Artifact validity matches the exists-nonempty-parseable rule**
    - **Validates: Requirements 10.3**
    - Tag: `Feature: engineering-video-generator, Property 15`; Hypothesis, ≥100 iterations.

  - [x] 4.4 Write property test for resume reuse / stop-on-invalid
    - **Property 16: Resume reuses valid artifacts and stops on the first invalid upstream**
    - **Validates: Requirements 10.5, 10.6**
    - Tag: `Feature: engineering-video-generator, Property 16`; Hypothesis, ≥100 iterations over upstream validity combinations.

- [x] 5. Implement the Research_Module (`research.py`)
  - [x] 5.1 Define the `LLMProvider` Protocol and OpenRouter implementation
    - Add the `LLMProvider` Protocol (`connectivity_check`, `research`) and `OpenRouterLLMProvider` using the shared OpenAI client (`base_url` → OpenRouter) with the `:online`/web-plugin web-grounded call returning prose plus citation URLs.
    - _Requirements: 1.1, 1.7_

  - [x] 5.2 Implement source ranking
    - Add a scoring function that retains official documentation and peer-reviewed papers over other references when selecting sources.
    - _Requirements: 1.3_

  - [x] 5.3 Write property test for source ranking
    - **Property 4: Source ranking retains official docs and papers over other references**
    - **Validates: Requirements 1.3**
    - Tag: `Feature: engineering-video-generator, Property 4`; Hypothesis, ≥100 iterations.

  - [x] 5.4 Implement `research_topic` orchestration with validate-then-write
    - Validate topic (1–500 non-whitespace chars); run `connectivity_check` self-test; call `research`; build `Script` and `Source` list from citations only; enforce every claim is source-backed; validate the whole `ResearchResult` through Pydantic; only then write `research.md`, `sources.json`, `script.json` atomically; stop without partial files on any failure or non-writable directory.
    - _Requirements: 1.1, 1.2, 1.4, 1.7, 1.8, 1.9, 1.10, 1.11_

  - [x] 5.5 Write property test for topic validation length bounds
    - **Property 1: Topic validation respects the non-whitespace length bounds**
    - **Validates: Requirements 1.2**
    - Tag: `Feature: engineering-video-generator, Property 1`; Hypothesis, ≥100 iterations incl. whitespace-only and boundary (1/500) inputs; assert no files written on reject.

  - [x] 5.6 Write property test for citation-only sources
    - **Property 3: Sources never contain a URL the provider did not cite**
    - **Validates: Requirements 1.7**
    - Tag: `Feature: engineering-video-generator, Property 3`; Hypothesis, ≥100 iterations.

  - [x] 5.7 Write unit tests for research failure paths
    - Cover invalid research output, invalid Script output (Pydantic failure), missing source URLs (URL not in citations), and research-provider failure using a fake `LLMProvider`; assert observable error indication and that no research files are written.
    - _Requirements: 1.8, 1.9, 1.10, 13.1, 13.2, 13.4_

- [x] 6. Checkpoint - Ensure research tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 7. Implement the Render_Module (`render_video.py`)
  - [x] 7.1 Implement Manim version gate and API introspection
    - Query installed Manim version; abort with detected-vs-expected error (no `animation.py`) if not exactly 0.22.0; introspect the installed `manim` API surface for prompt grounding and symbol checks.
    - _Requirements: 2.2, 2.3_

  - [x] 7.2 Implement `generate_animation_code`
    - Generate Manim code derived only from the approved `ResearchResult` and storyboard (no new technical claims); verify `output_dir` writable before writing; save `animation.py` and return its absolute path.
    - _Requirements: 2.1, 2.4, 2.5, 2.6_

  - [x] 7.3 Implement static checks and the Manim symbol check
    - Run `ast.parse` + `py_compile` within 30 s, plus a light symbol check against the introspected API surface that passes iff every referenced `manim` symbol exists.
    - _Requirements: 3.1_

  - [x] 7.4 Write property test for the static symbol check
    - **Property 5: Static symbol check passes exactly when all referenced Manim symbols exist**
    - **Validates: Requirements 2.2**
    - Tag: `Feature: engineering-video-generator, Property 5`; Hypothesis, ≥100 iterations.

  - [x] 7.5 Implement the restricted-subprocess sandbox
    - Launch `[sys.executable, "-m", "manim", "render", ...]` with a scrubbed env (secrets stripped, minimal `PATH` allowlist), `cwd=job.root`, `start_new_session=True`, 300 s wall-clock timeout with process-group kill, captured stdout/stderr, no Docker socket.
    - _Requirements: 3.2, 3.7, 3.9, 7.6_

  - [x] 7.6 Write property test for sandbox secret exclusion
    - **Property 8: The sandbox environment never carries secrets**
    - **Validates: Requirements 3.7**
    - Tag: `Feature: engineering-video-generator, Property 8`; Hypothesis, ≥100 iterations over arbitrary secret maps.

  - [x] 7.7 Implement ffprobe media validation for the silent video
    - Validate `video_silent.mp4` exists, decodes, resolution exact (0 px), fps within 0.1, duration within 0.5 s; record each as a pass/fail `RenderCheck` in `render_report.json` with measured vs expected.
    - _Requirements: 3.3, 3.4, 3.8_

  - [x] 7.8 Write property test for media (video) validation rule
    - **Property 6: Media (video) validation matches the tolerance rule and records every check**
    - **Validates: Requirements 3.4, 3.8**
    - Tag: `Feature: engineering-video-generator, Property 6`; Hypothesis, ≥100 iterations.

  - [x] 7.9 Implement `test_and_render` repair loop
    - Wire static checks → sandbox render → media validation; on failure feed captured stderr back to the LLM for repair, at most 2 repairs (3 total attempts); on exhaustion return a `RenderResult` with failed phase, error detail, and attempt count; record timeout failures.
    - _Requirements: 3.5, 3.6_

  - [x] 7.10 Write property test for bounded render attempts
    - **Property 7: Render attempts never exceed three and record the attempt count**
    - **Validates: Requirements 3.5, 3.6**
    - Tag: `Feature: engineering-video-generator, Property 7`; Hypothesis, ≥100 iterations over render-outcome sequences.

  - [x] 7.11 Write unit tests for render failure paths
    - Cover invalid generated Python (static-check fail), render subprocess failure (non-zero exit), render subprocess timeout (`TimeoutExpired`), missing video output, and corrupt/non-decoding output using patched `subprocess.run`/ffprobe fixtures; assert error indication and preserved `render_report.json`.
    - _Requirements: 13.1, 13.2, 13.4_

- [x] 8. Checkpoint - Ensure render tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 9. Implement the Voice_Module (`generate_voice.py`)
  - [x] 9.1 Define the `TTSProvider` Protocol and OpenRouter implementation
    - Add the `TTSProvider` Protocol (`synthesize`) and `OpenRouterTTSProvider` (ElevenLabs via OpenRouter) using the shared OpenAI client, vendor-neutral behind the Protocol.
    - _Requirements: 5.4, 5.6_

  - [x] 9.2 Implement `generate_voiceover` with verbatim narration and audio validation
    - Read narration from the approved `Script`; abort+record on empty narration; require TTS provider/model/voice present (abort+name missing setting); concatenate scene narration in order and submit verbatim; 120 s budget with provider-failure handling; save `voiceover.wav`; validate exists + decodes + ≥0.5 s non-silent speech (pydub/ffprobe); record results in `voice_report.json`, retaining partial output on validation failure.
    - _Requirements: 5.1, 5.2, 5.3, 5.5, 5.7, 5.8, 5.9, 5.10_

  - [x] 9.3 Implement `review_voiceover`
    - Expose the audio path to the CLI gate within 2 s of validation; the approval decision stays in `main.py`.
    - _Requirements: 6.1_

  - [x] 9.4 Write property test for verbatim narration submission
    - **Property 11: Narration is submitted to TTS verbatim**
    - **Validates: Requirements 5.3**
    - Tag: `Feature: engineering-video-generator, Property 11`; Hypothesis, ≥100 iterations incl. Unicode narration.

  - [x] 9.5 Write property test for audio validity rule
    - **Property 12: Audio validity matches the decode-and-non-silence rule**
    - **Validates: Requirements 5.9**
    - Tag: `Feature: engineering-video-generator, Property 12`; Hypothesis, ≥100 iterations over (decodes, non-silent-seconds) pairs.

  - [x] 9.6 Write unit tests for voice failure paths
    - Cover missing narration, missing TTS config, provider failure/no-audio, and audio validation failure using a fake `TTSProvider`; assert error indication and the `voiceover.wav` not-written vs partial-retained state.
    - _Requirements: 5.2, 5.5, 5.7, 5.10, 13.1, 13.2, 13.4_

- [x] 10. Checkpoint - Ensure voice tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 11. Implement the CLI gates in `main.py`
  - [x] 11.1 Implement shared gate normalization and classification
    - Add `prompt_gate` that trims/case-folds input and classifies `APPROVE`/`REVISE`/`REJECT`/`INVALID`/`TIMEOUT`, returning a `GateOutcome`; empty, whitespace, unrecognized, and timeout inputs are never approval.
    - _Requirements: 4.2, 4.8, 4.9, 6.2, 6.6_

  - [x] 11.2 Write property test for gate approval classification
    - **Property 9: Gate normalization approves only exact APPROVE variants**
    - **Validates: Requirements 4.2, 4.8, 4.9, 6.2, 6.6**
    - Tag: `Feature: engineering-video-generator, Property 9`; Hypothesis, ≥100 iterations.

  - [x] 11.3 Implement the video approval gate flow
    - Display absolute video path and request a decision; `APPROVE` proceeds to voiceover; `REVISE` without feedback re-prompts without regenerating; `REVISE` with 1–2000 chars records feedback and regenerates animation; `REJECT`/timeout(300 s)/invalid stop or re-request without ever invoking the Voice_Module while awaiting.
    - _Requirements: 4.1, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9_

  - [x] 11.4 Implement the audio approval gate flow
    - Request a decision after voiceover validation; `APPROVE` proceeds to assembly; `REVISE`/`REJECT` regenerate up to 3 cycles; on exhaustion/timeout(120 s)/invalid, never invoke assembly, return an "approval not obtained" error, and preserve the latest audio.
    - _Requirements: 6.3, 6.4, 6.5, 6.6, 6.7_

  - [x] 11.5 Write property test for audio gate cycle bound
    - **Property 10: The audio gate never regenerates more than three cycles and preserves audio on exhaustion**
    - **Validates: Requirements 6.5, 6.7**
    - Tag: `Feature: engineering-video-generator, Property 10`; Hypothesis, ≥100 iterations over non-APPROVE decision sequences.

  - [x] 11.6 Implement re-approval-on-change detection
    - When a regenerated artifact changes previously approved content, request approval again before proceeding; skip re-approval when content is unchanged.
    - _Requirements: 7.9_

  - [x] 11.7 Write property test for re-approval on change
    - **Property 19: Re-approval is required exactly when approved content changes**
    - **Validates: Requirements 7.9**
    - Tag: `Feature: engineering-video-generator, Property 19`; Hypothesis, ≥100 iterations.

- [x] 12. Implement FFmpeg precondition, assembly, and final validation in `main.py`
  - [x] 12.1 Implement the FFmpeg precondition check
    - Add `check_ffmpeg_available` that resolves an FFmpeg executable on PATH within 5 s before any other command processing; treat a non-completing check as unavailable and report that FFmpeg must be available on PATH.
    - _Requirements: 12.1, 12.2, 12.3_

  - [x] 12.2 Implement duration-sync check and FFmpeg assembly
    - Measure narration vs video duration; proceed only within `sync_tolerance_s` (default 2.0, configurable), else stop and report the mismatch without truncating narration; invoke FFmpeg via an argument list (`-c:v copy`, `-c:a aac`, explicit stream maps, no `-shortest`) to write `final.mp4`; on non-zero exit stop, preserve inputs, do not report success.
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7, 8.8_

  - [x] 12.3 Write property test for duration-sync decision
    - **Property 13: Duration-sync decision matches the tolerance**
    - **Validates: Requirements 8.5, 8.6**
    - Tag: `Feature: engineering-video-generator, Property 13`; Hypothesis, ≥100 iterations.

  - [x] 12.4 Write property test for subprocess argument-list invariant
    - **Property 20: Subprocess invocations always use argument lists, never a shell string**
    - **Validates: Requirements 7.6**
    - Tag: `Feature: engineering-video-generator, Property 20`; Hypothesis, ≥100 iterations over render/assembly invocations.

  - [x] 12.5 Implement final media validation
    - Add `validate_final` that verifies `final.mp4` exists and >0 bytes, decodes, has ≥1 video and ≥1 audio stream, completing within 60 s for files up to 2 GB; on failure stop within 60 s naming the failing check; on success print the absolute path and a per-check pass report.
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 7.7_

  - [x] 12.6 Write property test for final validation success rule
    - **Property 14: Reported final success implies a playable file with both streams**
    - **Validates: Requirements 9.2, 9.3**
    - Tag: `Feature: engineering-video-generator, Property 14`; Hypothesis, ≥100 iterations over probe results.

- [x] 13. Checkpoint - Ensure gate, assembly, and validation tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 14. Wire the CLI commands and orchestration in `main.py`
  - [x] 14.1 Implement argparse commands and argument validation
    - Expose `produce --topic`, `research --topic`, `render --job-id`, `voice --job-id`; reject missing/empty `--topic`/`--job-id` before creating any Job_Directory; keep orchestration-only logic (no research/animation/TTS implementation).
    - _Requirements: 7.1, 7.2, 7.3_

  - [x] 14.2 Implement dry-run and early cross-cutting ordering
    - Order early checks as config validation → FFmpeg precondition → research connectivity self-test → job work; implement dry-run that validates config, runs precondition + self-test, prints ordered planned stages, and exits non-zero on config failure, making no paid calls and executing no generated code.
    - _Requirements: 11.6, 11.7, 12.1_

  - [x] 14.3 Implement `run_produce` full pipeline orchestration
    - Run the exact sequence: create Job_Directory → research → generate+validate animation → render silent video → video gate → voiceover → audio gate → assembly → final validation → print output path and validation report; stop, report, and preserve artifacts on any step failure.
    - _Requirements: 7.4, 7.5, 7.8_

  - [x] 14.4 Implement `run_research`, `run_render`, and `run_voice` resume commands
    - `research` creates a job and runs the research stage; `render --job-id` and `voice --job-id` reuse valid upstream artifacts and stop naming any missing/invalid upstream artifact while preserving existing ones.
    - _Requirements: 10.5, 10.6_

  - [x] 14.5 Write unit tests for approval branches and resume behavior
    - Cover video approval vs rejection, voiceover approval vs rejection, audio/video duration mismatch, FFmpeg assembly failure, and correct resume behavior using fakes and patched subprocesses; assert proceed-vs-stop branches and artifact states; assert any unmocked external call fails the suite.
    - _Requirements: 13.1, 13.2, 13.3, 13.4, 13.5_

- [x] 15. Add the integration test and finalize the suite
  - [x] 15.1 Add a known-good local Manim scene and integration test
    - Check in a minimal offline Manim scene; render it through the real sandbox + ffprobe within 300 s asserting a non-corrupt `video_silent.mp4`; skip with a clear reason if FFmpeg is absent.
    - _Requirements: 13.6_

  - [x] 15.2 Add the autouse fixture that fails on unmocked external calls
    - Add a session-scoped autouse fixture in `conftest.py` that patches the OpenAI client constructor to raise if invoked, guaranteeing the unit suite makes zero paid calls.
    - _Requirements: 13.4, 13.5_

- [x] 16. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional test sub-tasks and can be skipped for a faster MVP, though Requirement 13 expects full failure/approval-path and property coverage.
- Each task references specific granular requirement clauses for traceability.
- Checkpoints enforce incremental validation between layers (models → research → render → voice → gates/assembly → orchestration → integration).
- Property-based tests use Hypothesis with ≥100 iterations, one test per correctness property, each tagged `Feature: engineering-video-generator, Property N: <text>`.
- Unit tests mock all external calls via fake `LLMProvider`/`TTSProvider` and patched `subprocess`/ffprobe so zero paid API calls occur; the integration test is the only test that touches real Manim/FFmpeg and is skipped when FFmpeg is absent.
- All concrete data models live in `models.py`; the four primary app files (`main.py`, `research.py`, `render_video.py`, `generate_voice.py`) hold logic only.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1"] },
    { "id": 1, "tasks": ["2.1", "2.3", "2.4", "2.5"] },
    { "id": 2, "tasks": ["2.2", "2.6", "2.7", "4.1", "4.2"] },
    { "id": 3, "tasks": ["4.3", "4.4", "5.1", "5.2", "7.1", "9.1", "11.1", "12.1"] },
    { "id": 4, "tasks": ["5.3", "5.4", "7.2", "7.3", "7.5", "7.7", "9.2", "9.3", "11.2", "12.2", "12.5"] },
    { "id": 5, "tasks": ["5.5", "5.6", "5.7", "7.4", "7.6", "7.8", "7.9", "9.4", "9.5", "9.6", "11.3", "11.4", "11.6", "12.3", "12.4", "12.6"] },
    { "id": 6, "tasks": ["7.10", "7.11", "11.5", "11.7", "14.1", "14.2"] },
    { "id": 7, "tasks": ["14.3", "14.4"] },
    { "id": 8, "tasks": ["14.5", "15.1", "15.2"] }
  ]
}
```
