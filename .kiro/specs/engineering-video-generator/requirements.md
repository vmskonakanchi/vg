# Requirements Document

## Introduction

The VG is a minimal Python command-line tool that produces technical explainer videos from a single topic string. The tool runs a staged pipeline: Topic → Research → Manim animation code generation → test and silent render → human video approval → voiceover (TTS) generation → human audio approval → FFmpeg assembly → final MP4.

The system is grounded in the current repository: Python 3.13 or later, Manim 0.22.0, the OpenAI SDK (3.29.0) pointed at OpenRouter for both LLM and TTS access, Pydantic 2.14.1, and pydub. FFmpeg is installed on the host and its availability is still verified at runtime before any FFmpeg-dependent command. No research/search provider library is installed yet, so a research provider must be chosen and configured.

The design is intentionally minimal: no web server, database, workflow engine, agent framework, or background scheduler. The goal is one working end-to-end topic. The application consists of exactly four primary files inside an `vg/` directory: `main.py` (CLI and orchestration only), `research.py`, `render_video.py`, and `generate_voice.py`, plus `tests/`, `artifacts/`, `pyproject.toml` (dependencies managed by uv, with an auto-generated `uv.lock` lockfile), `.env.example`, and `README.md`.

Two mandatory human gates exist: a human MUST approve the silent video before voiceover generation, and a human MUST approve the audio before FFmpeg assembly. Generated animation code is treated as untrusted and executed under sandbox restrictions.

## Glossary

- **VG**: The complete command-line application that orchestrates the full topic-to-MP4 pipeline.
- **CLI**: The command-line interface implemented in `main.py` that exposes the `produce`, `research`, `render`, and `voice` commands and performs orchestration only.
- **Research_Module**: The component implemented in `research.py` that researches a topic and produces structured outputs. Exposes `research_topic(topic, output_dir) -> ResearchResult`.
- **Render_Module**: The component implemented in `render_video.py` that generates Manim code and renders a silent video. Exposes `generate_animation_code(research, output_dir) -> Path` and `test_and_render(animation_path, output_dir) -> RenderResult`.
- **Voice_Module**: The component implemented in `generate_voice.py` that generates and reviews voiceover audio. Exposes `generate_voiceover(script, output_dir) -> Path` and `review_voiceover(audio_path) -> bool`.
- **LLM_Provider**: The large language model service accessed through the OpenAI SDK with `base_url` pointed at OpenRouter.
- **Research_Provider**: The configurable search/research service used to retrieve official documentation, papers, and reliable references.
- **TTS_Provider**: The text-to-speech service accessed through OpenRouter (ElevenLabs via OpenRouter, with no separate ElevenLabs library), exposed behind a small provider interface.
- **FFmpeg**: The external media tool invoked via subprocess to combine video and audio and to validate media files.
- **Manim**: The animation library (version 0.22.0) used to produce the silent video.
- **Job**: A single pipeline run identified by a unique Job_Id with a dedicated artifacts directory.
- **Job_Id**: The unique identifier for a Job, used as the artifacts subdirectory name under `artifacts/`.
- **Job_Directory**: The directory `artifacts/<job_id>/` that holds all artifacts for one Job.
- **Research_Result**: The Pydantic-validated return value of `research_topic`, containing the structured research outputs.
- **Script**: The structured, Pydantic-validated narration data stored in `script.json`, composed of ordered Scenes.
- **Scene**: One structured unit of the Script with fields `scene_id`, `title`, `narration`, `visual_description`, `technical_claims`, and `source_ids`.
- **Render_Result**: The return value of `test_and_render` describing render success, output path, and validation details.
- **Approval_Decision**: An explicit human response to a review gate; one of `APPROVE`, `REVISE`, or `REJECT`.
- **Sandbox**: The restricted subprocess or container environment in which generated animation code is executed, with no API keys or secrets, no unrestricted filesystem access, and no Docker socket exposure.
- **Dry_Run**: A mode that validates configuration and displays planned stages without making paid API calls or executing generated code.
- **Sync_Tolerance**: The configurable maximum allowed difference between narration audio duration and video duration.

## Requirements

### Requirement 1: Research a Topic into Structured Outputs

**User Story:** As a technical content creator, I want the tool to research a topic and produce a structured explanation, storyboard, and narration script backed by real sources, so that downstream animation and narration are accurate and traceable.

#### Acceptance Criteria

1. WHEN `research_topic(topic, output_dir)` is invoked with a topic containing 1 to 500 non-whitespace characters, THE Research_Module SHALL research the topic using the LLM_Provider and the Research_Provider and return a Research_Result.
2. IF the topic is empty or contains fewer than 1 or more than 500 non-whitespace characters, THEN THE Research_Module SHALL stop and report an input validation error without writing `research.md`, `sources.json`, or `script.json`.
3. WHEN researching a topic, THE Research_Module SHALL rank candidate sources so that official documentation and peer-reviewed papers are retained over other references when selecting sources.
4. WHEN research completes successfully, THE Research_Module SHALL write `research.md`, `sources.json`, and `script.json` into the provided output directory.
5. THE Research_Module SHALL structure the Script as Pydantic-validated data containing at least 1 Scene, in which each Scene contains `scene_id`, `title`, `narration`, `visual_description`, `technical_claims`, and `source_ids`.
6. THE Research_Module SHALL populate each Scene `source_ids` field with at least 1 identifier that references an entry present in `sources.json`.
7. THE Research_Module SHALL include in `sources.json` only source URLs that were returned by the Research_Provider.
8. IF the Research_Module cannot support a technical claim with a source from the Research_Provider, THEN THE Research_Module SHALL stop and report the unsupported claim without writing `research.md`, `sources.json`, or `script.json`.
9. IF research fails to produce a Research_Provider result for the topic, THEN THE Research_Module SHALL stop and report the research failure without writing `research.md`, `sources.json`, or `script.json`.
10. IF the generated Script fails Pydantic validation, THEN THE Research_Module SHALL stop and report the validation error without writing `research.md`, `sources.json`, or `script.json`.
11. IF the provided output directory is not writable, THEN THE Research_Module SHALL stop and report the output directory error without writing partial files.

### Requirement 2: Generate Manim Animation Code Against the Installed Library

**User Story:** As a technical content creator, I want animation code generated against the Manim library that is actually installed, so that the code runs without version mismatches.

#### Acceptance Criteria

1. WHEN `generate_animation_code(research, output_dir)` is invoked with an approved Research_Result, THE Render_Module SHALL generate Manim animation code derived from the research explanation and the Scene storyboard.
2. WHEN generating animation code, THE Render_Module SHALL query the installed Manim version and generate code that uses only import statements and API symbols present in the installed version.
3. IF the installed Manim version is not 0.22.0, THEN THE Render_Module SHALL abort and return an error indicating the detected version and the expected version 0.22.0 without writing `animation.py`.
4. IF the provided output directory does not exist or is not writable, THEN THE Render_Module SHALL abort and return an error without writing a partial `animation.py`.
5. WHEN animation code is generated, THE Render_Module SHALL save the code to `animation.py` in the provided output directory and return the absolute path of `animation.py`.
6. THE Render_Module SHALL derive all animation content exclusively from the approved Research_Result and SHALL NOT introduce technical claims absent from the approved Research_Result.

### Requirement 3: Test, Render, and Validate the Silent Video

**User Story:** As a technical content creator, I want generated animation code validated and rendered to a silent video with media checks, so that I only review videos that actually decode and match expectations.

#### Acceptance Criteria

1. WHEN `test_and_render(animation_path, output_dir)` is invoked, THE Render_Module SHALL run syntax and static checks on the animation code, completing those checks within 30 seconds, before executing the animation.
2. WHEN the animation code passes static checks, THE Render_Module SHALL execute the animation inside a Sandbox.
3. WHEN animation execution succeeds, THE Render_Module SHALL render a silent and low quality MP4 to `video_silent.mp4` in the provided output directory.
4. WHEN a silent video is rendered, THE Render_Module SHALL validate that the output file exists, decodes as video, matches the configured resolution within 0 pixels, matches the configured frame rate within 0.1 fps, and matches the expected duration within 0.5 seconds, and SHALL record each check as a pass or fail result in `render_report.json`.
5. IF static checks or rendering fail, THEN THE Render_Module SHALL attempt automatic code repair at most 2 times, for a maximum of 3 total render attempts, before stopping.
6. WHEN all automatic repair attempts are exhausted without a valid video, THE Render_Module SHALL stop and return a Render_Result that records the failed phase, an error description, and the attempt count.
7. WHILE executing generated animation code, THE Render_Module SHALL run the Sandbox without API keys or secrets, without unrestricted filesystem access, and without Docker socket exposure.
8. IF video validation detects a missing, non-decoding, or dimension-mismatched output, THEN THE Render_Module SHALL report the specific failing check in `render_report.json` with the measured and expected values.
9. IF Sandbox execution of the animation does not complete within 300 seconds, THEN THE Render_Module SHALL terminate the execution and record a timeout failure in `render_report.json`.

### Requirement 4: Human Video Approval Gate

**User Story:** As a technical content creator, I want to explicitly approve the silent video before any voiceover is generated, so that I never pay for narration of a video I have not accepted.

#### Acceptance Criteria

1. WHEN a silent video passes validation during the `produce` pipeline, THE CLI SHALL display the absolute video file path and request an Approval_Decision.
2. THE CLI SHALL accept only the case-insensitive, whitespace-trimmed values `APPROVE`, `REVISE`, or `REJECT` as a valid Approval_Decision at the video gate.
3. WHILE awaiting a video Approval_Decision, THE CLI SHALL NOT generate voiceover audio and SHALL NOT invoke the Voice_Module.
4. WHEN the user responds `APPROVE` at the video gate, THE CLI SHALL proceed to voiceover generation.
5. IF the user responds `REVISE` at the video gate without providing feedback, THEN THE CLI SHALL re-prompt for feedback without regenerating the animation.
6. WHEN the user responds `REVISE` at the video gate with feedback of 1 to 2000 characters, THE CLI SHALL record the feedback and regenerate the animation code and silent video.
7. WHEN the user responds `REJECT` at the video gate, THE CLI SHALL stop the pipeline and leave existing artifacts on disk unmodified, and SHALL display a rejection message.
8. IF the user provides no response within 300 seconds at the video gate, THEN THE CLI SHALL treat the response as not approved, SHALL NOT proceed to voiceover generation, and SHALL display a timeout message.
9. IF the user provides empty input or an unrecognized value at the video gate, THEN THE CLI SHALL treat the response as not approved, SHALL NOT proceed to voiceover generation, and SHALL re-request the Approval_Decision.

### Requirement 5: Generate Voiceover from the Approved Script

**User Story:** As a technical content creator, I want narration spoken verbatim from the approved script using a configurable TTS provider, so that the audio matches the researched content exactly.

#### Acceptance Criteria

1. WHEN `generate_voiceover(script, output_dir)` is invoked, THE Voice_Module SHALL read narration text from the approved Script.
2. IF the approved Script contains no narration text or the narration text is empty, THEN THE Voice_Module SHALL abort voiceover generation, skip writing `voiceover.wav`, and record a validation failure indicating missing narration text in `voice_report.json`.
3. THE Voice_Module SHALL synthesize speech from the approved Script narration verbatim, preserving the narration text character-for-character without insertions, deletions, or substitutions.
4. WHEN voiceover generation runs, THE Voice_Module SHALL request speech through the TTS_Provider using the configured TTS provider, model, and voice.
5. IF the configured TTS provider, model, or voice is missing or unset, THEN THE Voice_Module SHALL abort voiceover generation, skip writing `voiceover.wav`, and record a configuration failure indicating the specific missing setting in `voice_report.json`.
6. THE Voice_Module SHALL access the TTS_Provider through a provider interface that is independent of any single vendor library.
7. IF the TTS_Provider request fails or returns no audio data within 120 seconds, THEN THE Voice_Module SHALL abort voiceover generation, skip writing `voiceover.wav`, and record a provider failure indicating the request did not complete in `voice_report.json`.
8. WHEN speech is synthesized, THE Voice_Module SHALL save the audio to `voiceover.wav` and record results in `voice_report.json`.
9. WHEN audio is saved, THE Voice_Module SHALL validate that `voiceover.wav` exists, decodes as audio, and contains at least 0.5 seconds of non-silent speech.
10. IF audio validation detects a missing, non-decoding, or empty audio file, THEN THE Voice_Module SHALL record the specific validation failure in `voice_report.json` and retain any partial output file for inspection.

### Requirement 6: Human Audio Approval Gate

**User Story:** As a technical content creator, I want to review and explicitly approve the voiceover before assembly, so that the final video uses narration I have accepted.

#### Acceptance Criteria

1. WHEN a voiceover passes validation during the `produce` pipeline, THE Voice_Module SHALL expose the audio file path and request an Approval_Decision through `review_voiceover(audio_path)` within 2 seconds of validation completion.
2. THE CLI SHALL accept only the case-insensitive values `APPROVE`, `REVISE`, or `REJECT` as a valid Approval_Decision at the audio gate, after trimming leading and trailing whitespace.
3. WHILE awaiting an audio Approval_Decision, THE CLI SHALL NOT invoke FFmpeg assembly.
4. WHEN the user responds `APPROVE` at the audio gate, THE CLI SHALL proceed to FFmpeg assembly.
5. WHEN the user responds `REVISE` or `REJECT` at the audio gate, THE CLI SHALL regenerate the voiceover and request a new Approval_Decision, up to a maximum of 3 regeneration cycles.
6. IF the user has provided no response within 120 seconds, provides empty input, or provides a value that is not `APPROVE`, `REVISE`, or `REJECT` at the audio gate, THEN THE CLI SHALL treat the response as not approved, SHALL NOT invoke FFmpeg assembly, and SHALL re-request the Approval_Decision with an indication that the previous input was not accepted.
7. IF the maximum of 3 regeneration cycles is reached without an `APPROVE` decision, THEN THE CLI SHALL terminate the audio gate, SHALL NOT invoke FFmpeg assembly, and SHALL return an error indication that approval was not obtained while preserving the most recently generated audio file.

### Requirement 7: CLI Commands and Orchestration

**User Story:** As a technical content creator, I want clear CLI commands that orchestrate the pipeline without embedding research, animation, or TTS logic, so that responsibilities stay separated and the pipeline is predictable.

#### Acceptance Criteria

1. THE CLI SHALL expose the commands `produce --topic`, `research --topic`, `render --job-id`, and `voice --job-id`.
2. IF a required argument `--topic` or `--job-id` is missing or empty, THEN THE CLI SHALL reject the command, report the missing argument, and SHALL NOT create a Job_Directory.
3. THE CLI SHALL contain orchestration logic only and SHALL NOT contain research logic, animation-generation logic, or TTS implementation logic.
4. WHEN `produce --topic` is invoked, THE CLI SHALL run the pipeline in the exact sequential order: create Job_Directory, then research, then generate and validate animation code, then render the silent video, then the video approval gate, then voiceover generation, then the audio approval gate, then FFmpeg assembly, then final validation, then print the output path and validation report.
5. IF any `produce` pipeline step fails, THEN THE CLI SHALL stop, report an error indication, preserve existing artifacts, and SHALL NOT progress to later steps.
6. WHEN invoking external tools or executing generated code, THE CLI SHALL use subprocess calls with argument lists and SHALL NOT pass untrusted code through a shell command string.
7. WHEN final validation runs, THE CLI SHALL produce a validation report that states the pass or fail result of each validation check.
8. WHEN the user responds `REVISE` at any gate, THE CLI SHALL record the feedback and regenerate the affected artifact.
9. IF a regenerated artifact changes content that was previously approved, THEN THE CLI SHALL request approval again for the affected content before proceeding.

### Requirement 8: FFmpeg Assembly and Duration Synchronization

**User Story:** As a technical content creator, I want the final video assembled with preserved quality and verified synchronization, so that narration and visuals stay aligned and nothing is silently cut.

#### Acceptance Criteria

1. WHEN assembling the final video, THE CLI SHALL invoke FFmpeg through subprocess with an argument list to combine `video_silent.mp4` and `voiceover.wav` into `final.mp4`.
2. THE CLI SHALL produce a final video whose resolution and frame rate equal the source video resolution and frame rate.
3. WHERE no explicit retiming configuration is provided, THE CLI SHALL assemble narration without stretching or changing the playback speed of the narration.
4. WHEN assembling, THE CLI SHALL compare the narration audio duration against the video duration.
5. WHEN the difference between narration audio duration and video duration is within the Sync_Tolerance, THE CLI SHALL proceed with assembly.
6. IF the difference between narration audio duration and video duration exceeds the Sync_Tolerance, which defaults to 2.0 seconds and is configurable, THEN THE CLI SHALL stop the pipeline and report the duration mismatch without truncating the narration.
7. IF the FFmpeg subprocess exits with a non-zero status, THEN THE CLI SHALL stop, report the assembly failure, preserve the input files, and SHALL NOT report success.
8. WHEN assembly succeeds, THE CLI SHALL save the combined output to `final.mp4`.

### Requirement 9: Final Media Validation

**User Story:** As a technical content creator, I want the final MP4 validated before the tool reports success, so that I can trust a reported completion means a playable file.

#### Acceptance Criteria

1. WHEN `final.mp4` is produced, THE CLI SHALL verify that the file exists at the expected output path and has a size greater than 0 bytes.
2. WHEN `final.mp4` is produced, THE CLI SHALL verify that the file decodes as video and contains at least one video stream and at least one audio stream.
3. IF `final.mp4` does not exist, is 0 bytes, fails to decode, or is missing either a video stream or an audio stream, THEN THE CLI SHALL stop within 60 seconds of starting validation and report an error indicating which specific check failed, without reporting pipeline success.
4. WHEN final validation succeeds, THE CLI SHALL print the absolute `final.mp4` output path and a validation report listing each check performed with a pass result.
5. WHEN final validation runs, THE CLI SHALL complete all validation checks within 60 seconds for a file up to 2 GB in size.

### Requirement 10: Artifact Persistence and Job Resume

**User Story:** As a technical content creator, I want every stage written to a per-job directory and reusable on resume, so that I can inspect intermediate results and avoid repeating expensive steps.

#### Acceptance Criteria

1. THE VG SHALL store all artifacts for a Job under `artifacts/<job_id>/`.
2. THE VG SHALL write the artifacts `research.md`, `sources.json`, `script.json`, `animation.py`, `video_silent.mp4`, `render_report.json`, `voiceover.wav`, `voice_report.json`, and `final.mp4` into the Job_Directory as their stages complete.
3. THE VG SHALL treat an artifact as valid when the artifact exists, is non-empty, and is parseable in its declared format, such that JSON files parse as JSON and media files decode.
4. WHEN a stage is about to perform an expensive operation, THE VG SHALL write its available intermediate artifacts before starting that operation.
5. WHEN the `render --job-id` or `voice --job-id` command resumes a Job, THE CLI SHALL reuse existing valid artifacts from the Job_Directory instead of regenerating them.
6. IF a required upstream artifact is missing or fails validity during resume, THEN THE CLI SHALL stop and report the specific missing or invalid artifact while preserving existing artifacts.

### Requirement 11: Configuration, Secrets, and Dry Run

**User Story:** As a technical content creator, I want all providers and settings configured through environment variables with validation and a dry-run mode, so that I can verify setup before incurring paid API calls.

#### Acceptance Criteria

1. THE VG SHALL read configuration from environment variables documented in `.env.example`, including LLM provider and model, Research_Provider, TTS provider, model, and voice, render resolution and frame rate, output directory, API timeout, and retry limits.
2. WHEN the VG starts a stage that makes a paid API call, THE VG SHALL validate that the required configuration values for that stage are present and non-empty before making the call.
3. IF a required configuration value is missing or empty before a paid API call, THEN THE VG SHALL stop and report each missing or empty value by name without making the call.
4. IF the configured API timeout is outside the range of 1 to 600 seconds or a configured retry limit is outside the range of 0 to 10 attempts, THEN THE VG SHALL stop and report the out-of-range value by name without making a paid API call.
5. THE VG SHALL exclude secret values from all log output by substituting a fixed redaction marker.
6. WHERE Dry_Run mode is selected, THE VG SHALL validate configuration and display the ordered planned pipeline stages without making paid API calls and without executing generated code.
7. IF configuration validation fails WHILE Dry_Run mode is selected, THEN THE VG SHALL report the failing values by name and exit with a non-success status.

### Requirement 12: FFmpeg Precondition Validation

**User Story:** As a technical content creator, I want the tool to confirm FFmpeg is available before relying on it, so that the pipeline fails early with a clear message instead of mid-assembly.

#### Acceptance Criteria

1. WHEN the VG starts a command that depends on FFmpeg, THE VG SHALL verify that an FFmpeg executable is resolvable on the system PATH before any other command processing, completing the check within 5 seconds.
2. IF no FFmpeg executable is resolvable on the system PATH, THEN THE VG SHALL terminate without starting any video assembly work and report that FFmpeg must be installed as a prerequisite.
3. IF the FFmpeg availability check does not complete within 5 seconds, THEN THE VG SHALL treat FFmpeg as unavailable and report the precondition failure.

### Requirement 13: Automated Test Coverage

**User Story:** As a maintainer, I want pytest coverage of the failure and approval paths with mocked external calls, so that regressions in the pipeline are caught without incurring paid API usage.

#### Acceptance Criteria

1. THE VG SHALL include pytest tests covering each discrete path of invalid research output, invalid Script output, missing source URLs, invalid generated Python, render subprocess failure, render subprocess timeout, missing video output, corrupt video output, video approval, video rejection, voiceover approval, voiceover rejection, audio and video duration mismatch, FFmpeg assembly failure, and correct resume behavior, and each test SHALL produce a deterministic pass or fail result.
2. THE VG SHALL ensure each failure-path test asserts an observable error indication and the expected artifact state of either not written or preserved.
3. THE VG SHALL ensure each approval or rejection test asserts the correct branch outcome of proceed versus stop.
4. THE VG SHALL mock all external API calls in unit tests so that unit tests make zero paid API calls.
5. IF a unit test triggers an unmocked external call, THEN the test suite SHALL fail.
6. THE VG SHALL include at least one integration test that renders a known-good local animation example, completing within 300 seconds and asserting a non-corrupt output file.
