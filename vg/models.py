"""Shared data models for the VG pipeline.

Support module (not a primary app file). Holds ALL concrete data models -
dataclasses and Pydantic models - imported by the four primary application
files. No orchestration, research, codegen, TTS, or I/O logic.

Implemented incrementally by later tasks.
"""
import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, HttpUrl, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Scene(BaseModel):                              # one storyboard beat of the explainer
    model_config = ConfigDict(extra="forbid")        # reject stray fields

    scene_id: str                                    # stable, unique within a Script
    title: str                                       # short scene heading
    narration: str                                   # spoken verbatim by TTS (Req 5.3)
    visual_description: str                           # what the animation shows
    technical_claims: list[str]                       # each must be source-backed (Req 1.8)
    source_ids: list[str] = Field(min_length=1)      # >= 1 referenced source (Req 1.6)


class Script(BaseModel):                             # ordered storyboard for one video
    model_config = ConfigDict(extra="forbid")        # reject stray fields

    scenes: list[Scene] = Field(min_length=1)        # ordered; >= 1 scene (Req 1.5)


class Source(BaseModel):                             # a cited research reference
    model_config = ConfigDict(extra="forbid")        # reject stray fields

    id: str                                          # referenced by Scene.source_ids
    url: HttpUrl                                      # must come from provider citations (Req 1.7)
    title: str                                       # human-readable source title
    claims_supported: list[str]                       # claims this source backs


class ResearchResult(BaseModel):                     # full research output for a topic
    model_config = ConfigDict(extra="forbid")        # reject stray fields

    research_md: str                                 # persisted to research.md
    sources: list[Source] = Field(min_length=1)      # cited sources
    script: Script                                   # derived storyboard

    @model_validator(mode="after")
    def _source_ids_resolve(self) -> "ResearchResult":   # every Scene.source_ids resolves to a Source.id (Req 1.6)
        known_ids = {source.id for source in self.sources}   # ids available in sources.json
        for scene in self.script.scenes:
            for source_id in scene.source_ids:
                if source_id not in known_ids:
                    raise ValueError(
                        f"Scene {scene.scene_id!r} references unknown source id {source_id!r}"
                    )
        return self


class RenderCheck(BaseModel):                        # one media-validation measurement
    model_config = ConfigDict(extra="forbid")        # reject stray fields

    name: str                                        # e.g. "resolution", "fps", "duration"
    passed: bool                                     # whether this check passed
    expected: str                                    # expected value
    measured: str                                    # actual measured value


class RenderResult(BaseModel):                       # outcome of test_and_render
    model_config = ConfigDict(extra="forbid")        # reject stray fields

    success: bool                                    # overall render success
    output_path: Path | None                         # video_silent.mp4 if produced
    checks: list[RenderCheck]                         # persisted into render_report.json (Req 3.4)
    attempts: int                                    # 1..3 (Req 3.5, 3.6)
    failed_phase: str | None                         # "static" | "render" | "validation" | "timeout"
    error_detail: str | None                         # description of the failure


class RenderReport(BaseModel):                       # render_report.json on disk
    model_config = ConfigDict(extra="forbid")        # reject stray fields

    success: bool                                    # overall render success
    attempts: int                                    # attempts made (1..3)
    checks: list[RenderCheck]                         # per-check results
    failed_phase: str | None                         # phase that failed, if any
    error_detail: str | None                         # failure description


class VoiceReport(BaseModel):                        # voice_report.json on disk
    model_config = ConfigDict(extra="forbid")        # reject stray fields

    success: bool                                    # overall voiceover success
    failure_kind: str | None                         # "missing_narration" | "config" | "provider" | "audio_validation"
    detail: str | None                               # failure description
    audio_path: Path | None                          # voiceover.wav if produced
    non_silent_seconds: float | None                 # measured non-silent speech length
    narration_chars: int | None                      # length of verbatim text submitted


@dataclass
class Citation:                                      # a single cited URL from annotations
    url: str                                         # cited URL (only these enter sources.json) (Req 1.7)
    title: str                                       # citation title


@dataclass
class LLMResearchResponse:                            # one web-grounded research call result
    content: str                                     # model's research prose
    citations: list[Citation]                        # URL + title from annotations


@dataclass
class ResearchConnectivity:                           # result of the research self-test (Req 1.9)
    web_search_available: bool                       # whether the model performed web search
    citations_returned: int                          # must be >= 1 to pass
    detail: str                                      # human-readable explanation


@dataclass
class GateOutcome:                                   # classified result of a human gate (Req 4.2)
    decision: str                                    # "APPROVE" | "REVISE" | "REJECT" | "INVALID" | "TIMEOUT"
    feedback: str | None                             # optional REVISE feedback (video gate)


class VideoGateDecision(str, Enum):                  # terminal outcome of the video approval gate (Req 4)
    """What the video gate tells the orchestrator to do next (Req 4.4-4.9).

    This is a *terminal* instruction: the gate loop internally handles the
    non-terminal cases (empty-REVISE re-prompt, invalid re-request) and only
    returns one of these four outcomes. The gate NEVER invokes the Voice_Module
    or any generation itself (Req 4.3); it hands this decision back so the
    orchestrator can act on it.
    """

    APPROVED = "APPROVED"        # user approved -> orchestrator proceeds to voiceover (Req 4.4)
    REGENERATE = "REGENERATE"    # REVISE with 1-2000 char feedback -> regenerate animation (Req 4.6)
    REJECTED = "REJECTED"        # user rejected -> stop, artifacts preserved (Req 4.7)
    TIMED_OUT = "TIMED_OUT"      # no response within the timeout -> not approved, stop (Req 4.8)


@dataclass
class VideoGateResult:                                # structured outcome of the video approval gate (Req 4)
    decision: VideoGateDecision                       # terminal instruction for the orchestrator
    feedback: str | None = None                       # recorded REVISE feedback, set only for REGENERATE (Req 4.6)
    message: str | None = None                        # human-readable rejection/timeout message (Req 4.7, 4.8)


class AudioGateDecision(str, Enum):                  # terminal outcome of the audio approval gate (Req 6)
    """What the audio gate tells the orchestrator to do next (Req 6.4, 6.7).

    This is a *terminal* instruction returned once the audio gate loop has run
    to completion. Unlike the video gate, the audio gate owns its own
    REVISE/REJECT regeneration loop (bounded at 3 cycles, Req 6.5) via an
    injected ``regenerate`` seam, so the only terminal results it ever returns
    are:

    - ``APPROVED``: the user approved -> orchestrator proceeds to FFmpeg
      assembly (Req 6.4).
    - ``NOT_OBTAINED``: the 3 regeneration cycles were exhausted without an
      APPROVE -> do NOT invoke assembly; an "approval not obtained" error is
      returned and the most recently generated audio is preserved (Req 6.7).

    The gate NEVER invokes FFmpeg assembly itself (Req 6.3); it only returns
    this decision (and, via the injected seam, triggers voiceover regeneration).
    """

    APPROVED = "APPROVED"            # user approved -> orchestrator proceeds to assembly (Req 6.4)
    NOT_OBTAINED = "NOT_OBTAINED"    # 3 cycles exhausted w/o APPROVE -> no assembly, audio preserved (Req 6.7)


@dataclass
class AudioGateResult:                                # structured outcome of the audio approval gate (Req 6)
    decision: AudioGateDecision                       # terminal instruction for the orchestrator
    audio_path: Path | None = None                    # most recently generated audio, preserved on exhaustion (Req 6.7)
    message: str | None = None                        # "approval not obtained" error on exhaustion (Req 6.7)
    cycles_used: int = 0                              # regeneration cycles consumed (0..3, Req 6.5)


@dataclass
class AssemblyResult:                                # outcome of FFmpeg assembly (Req 8.1)
    success: bool                                    # whether final.mp4 was produced
    output_path: Path | None                         # final.mp4 if produced
    detail: str | None                               # failure/mismatch description


@dataclass
class FinalValidation:                               # outcome of final.mp4 validation (Req 9.2)
    success: bool                                    # whether all checks passed
    has_video_stream: bool                           # >= 1 video stream present
    has_audio_stream: bool                           # >= 1 audio stream present
    detail: str | None                               # failing-check description


@dataclass
class JobPaths:                                      # resolved artifact paths for one job (Req 10.1)
    root: Path                                       # artifacts/<job_id>/
    research_md: Path                                # research stage: research.md
    sources_json: Path                               # research stage: sources.json
    script_json: Path                                # research stage: script.json
    animation_py: Path                               # render stage: animation.py
    video_silent: Path                               # render stage: video_silent.mp4
    render_report: Path                              # render stage: render_report.json
    voiceover_wav: Path                              # voice stage: voiceover.wav
    voice_report: Path                               # voice stage: voice_report.json
    final_mp4: Path                                  # assembly stage: final.mp4
    thumbnail_png: Path | None = None                # thumbnail stage: thumbnail.png
    description_md: Path | None = None               # description stage: description.md
    guidelines_txt: Path | None = None               # custom guidelines: guidelines.txt

# Fixed marker substituted for secret values in all output (Req 11.5).
REDACTION_MARKER = "***REDACTED***"

# Required non-empty config values per pipeline stage (Req 11.2, 11.3).
# Each stage lists the Config field names that must be present and non-empty
# before that stage makes a paid API call.
_STAGE_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "research": ("openrouter_api_key", "llm_model", "research_provider"),   # LLM web research call
    "tts": ("openrouter_api_key", "tts_provider", "tts_model", "tts_voice"),  # voiceover call (Req 5.5)
    # Assembly muxes local media with FFmpeg: no paid API call, so no provider
    # credentials are required. The FFmpeg precondition is enforced separately.
    "assembly": (),
    "thumbnail": ("openrouter_api_key", "thumbnail_model"),  # image generation call
    "description": ("openrouter_api_key",),                 # YouTube description call
}


class ConfigError(ValueError):                       # raised when stage config is missing/empty or out of range
    """Configuration validation failure naming the offending field(s)."""


class Config(BaseSettings):                          # all runtime settings (Req 11)
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")   # load from env / .env, ignore extras

    # --- providers / secrets ---
    openrouter_api_key: SecretStr                    # required; redacted (Req 11.5)
    openrouter_base_url: str = "https://openrouter.ai/api/v1"   # OpenRouter-compatible base URL
    llm_provider: str = "openrouter"                 # LLM provider identifier
    llm_model: str                                   # web-search capable model (e.g. "...:online")
    code_llm_model: str = ""                          # CODE_LLM_MODEL for codegen/non-websearch tasks; falls back to llm_model when empty
    content_model: str = ""                           # CONTENT_MODEL for YouTube description/metadata generation; falls back to effective_code_model
    research_provider: str = "openrouter-web"        # the model's own browsing
    tts_provider: str                                # TTS provider (Req 5.5)
    tts_model: str                                   # TTS model (Req 5.5)
    tts_voice: str                                   # TTS voice (Req 5.5)
    tts_format: str = Field(                         # TTS response format (e.g. mp3, wav, opus, aac)
        "mp3",
        validation_alias=AliasChoices("tts_format", "tts_response_format"),
    )
    thumbnail_model: str = Field(                    # image model for generating video thumbnails
        "",
        validation_alias=AliasChoices("thumbnail_model", "thumbnail_gen_model"),
    )
    # --- render settings ---
    render_width: int = 1920                         # output width in pixels
    render_height: int = 1080                        # output height in pixels
    render_fps: float = 30.0                         # output frame rate
    # --- io ---
    output_dir: Path = Path("artifacts")             # per-job artifact root
    # --- timeouts / retries (validated bounds) ---
    api_timeout_s: int = Field(60, ge=1, le=600)     # per-call API timeout (Req 11.4)
    retry_limit: int = Field(2, ge=0, le=10)         # max automatic retries (Req 11.4)
    # --- assembly ---
    sync_tolerance_s: float = 2.0                    # max narration/video duration delta (Req 8.6)
    audio_speed: float | None = Field(None, ge=0.5, le=2.0)  # manual audio speed multiplier (via atempo)
    sync_mode: str = Field(                          # assembly sync mode: "interactive" | "stretch" | "pad" | "exact"
        "interactive",
        validation_alias=AliasChoices("sync_mode", "assembly_sync_mode"),
    )
    interactive_assembly: bool = True                # whether to prompt for assembly sync options when interactive

    @field_validator("audio_speed", mode="before")
    @classmethod
    def _parse_audio_speed(cls, value: object) -> float | None:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return float(value)
    # --- mode ---
    dry_run: bool = False                            # validate + plan without paid calls
    # --- logging ---
    log_level: str = "INFO"                          # LOG_LEVEL: DEBUG|INFO|WARNING|ERROR|CRITICAL

    def _field_value(self, name: str) -> object:     # resolve a field value, unwrapping SecretStr
        value = getattr(self, name)
        if isinstance(value, SecretStr):
            return value.get_secret_value()
        return value

    @property
    def effective_code_model(self) -> str:           # model used for codegen/repair and other non-websearch tasks
        """The model for code generation / repair and other non-browsing tasks.

        Returns ``code_llm_model`` when set, otherwise falls back to
        ``llm_model`` so configs that do not define ``CODE_LLM_MODEL`` keep
        working. A dedicated code model avoids asking the web-search (``:online``)
        model to emit code, which it is not tuned for.
        """
        code_model = (self.code_llm_model or "").strip()
        return code_model or self.llm_model

    @property
    def effective_content_model(self) -> str:
        """The model for generating descriptions and YouTube content.

        Returns ``content_model`` when set, otherwise falls back to
        ``effective_code_model`` (or ``llm_model``).
        """
        model = (self.content_model or "").strip()
        return model or self.effective_code_model

    @property
    def tts_response_format(self) -> str:
        """The configured audio format requested from the TTS provider."""
        fmt = (self.tts_format or "mp3").strip().lower()
        return fmt or "mp3"

    def missing_required(self, stage: str) -> list[str]:   # names of missing/empty required values for a stage (Req 11.3)
        required = _STAGE_REQUIRED_FIELDS.get(stage)
        if required is None:
            raise ValueError(f"Unknown stage {stage!r}")
        missing: list[str] = []
        for name in required:
            value = self._field_value(name)
            if value is None or (isinstance(value, str) and value.strip() == ""):
                missing.append(name)
        return missing

    def validate_stage(self, stage: str) -> None:    # stop and report missing/empty or out-of-range values by name (Req 11.2-11.4)
        missing = self.missing_required(stage)
        if missing:
            raise ConfigError(
                "Missing or empty required configuration value(s): " + ", ".join(missing)
            )

    def __repr__(self) -> str:                        # redact secrets so they never appear in output (Req 11.5)
        parts = []
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, SecretStr):
                parts.append(f"{name}={REDACTION_MARKER}")
            else:
                parts.append(f"{name}={value!r}")
        return f"{type(self).__name__}({', '.join(parts)})"

    __str__ = __repr__                                # str() is also redacted


class SecretRedactingFilter(logging.Filter):          # log filter substituting the redaction marker for secrets (Req 11.5)
    """Replace known secret substrings in log records with REDACTION_MARKER."""

    def __init__(self, secrets: list[str] | None = None) -> None:
        super().__init__()
        # keep only non-empty secret values to redact
        self._secrets = [s for s in (secrets or []) if s]

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = message
        for secret in self._secrets:
            redacted = redacted.replace(secret, REDACTION_MARKER)
        if redacted != message:
            # overwrite the formatted message with the redacted text
            record.msg = redacted
            record.args = ()
        return True


# --------------------------------------------------------------------------- #
# Logging configuration (LOG_LEVEL) and token/cost accounting
# --------------------------------------------------------------------------- #

_VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def configure_logging(config: "Config") -> logging.Logger:
    """Configure the ``vg`` logger from ``config.log_level`` and return it.

    Honors the ``LOG_LEVEL`` setting (``.env`` / env var), one of DEBUG, INFO,
    WARNING, ERROR, CRITICAL (case-insensitive; an unknown value falls back to
    INFO). A single stderr stream handler is attached to the package logger with
    a timestamped format, and the :class:`SecretRedactingFilter` is installed on
    it with the OpenRouter API key so the secret can never appear in any log
    line (Req 11.5). Calling this more than once is safe: it replaces the
    package logger's handlers rather than stacking new ones.
    """
    level_name = (getattr(config, "log_level", None) or "INFO").strip().upper()
    level = getattr(logging, level_name, logging.INFO)

    logger = logging.getLogger("vg")
    logger.setLevel(level)
    # Replace any handlers from a previous call so repeated configuration does
    # not emit duplicate lines.
    for existing in list(logger.handlers):
        logger.removeHandler(existing)

    handler = logging.StreamHandler()   # defaults to stderr
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    )
    # Redact the live API key from every record (Req 11.5).
    secret = ""
    try:
        secret = config.openrouter_api_key.get_secret_value()
    except Exception:  # pragma: no cover - defensive; a missing secret just skips redaction
        secret = ""
    handler.addFilter(SecretRedactingFilter([secret] if secret else []))

    logger.addHandler(handler)
    # Do not propagate to the root logger: the package handler is the single
    # sink, so lines are not duplicated by a root handler a caller may have set.
    logger.propagate = False
    return logger


@dataclass
class UsageRecord:                                   # token/cost usage for one paid API call
    stage: str                                       # pipeline stage, e.g. "research" | "voiceover"
    model: str                                       # model/voice identifier the call used
    prompt_tokens: int | None = None                 # input tokens (None when the API omits them)
    completion_tokens: int | None = None             # output tokens
    total_tokens: int | None = None                  # prompt + completion
    cost_usd: float | None = None                    # cost in credits (USD) when the API reports it
    detail: str | None = None                        # free-form note (e.g. "audio: no token usage")


class CostTracker:                                   # accumulates per-stage usage + a final total
    """Collects :class:`UsageRecord`s across stages and renders a cost report.

    The pipeline records one entry per paid API call (research LLM call, each
    render repair/codegen call, the TTS synthesis, ...). ``summary()`` returns a
    human-readable per-stage breakdown plus the grand total of tokens and cost,
    which the CLI logs at the end of a run. Token/cost fields are optional
    because not every provider/endpoint returns them (TTS, for instance, reports
    no token usage), so unknown values render as ``n/a`` rather than ``0``.
    """

    def __init__(self) -> None:
        self._records: list[UsageRecord] = []

    def record(self, usage: UsageRecord) -> None:
        """Append one call's usage to the running tally."""
        self._records.append(usage)

    @property
    def records(self) -> list[UsageRecord]:
        return list(self._records)

    def total_tokens(self) -> int:
        """Sum of total_tokens across records that reported them."""
        return sum(r.total_tokens or 0 for r in self._records)

    def total_cost_usd(self) -> float | None:
        """Sum of reported costs, or None when no record carried a cost."""
        costs = [r.cost_usd for r in self._records if r.cost_usd is not None]
        return sum(costs) if costs else None

    def summary(self) -> str:
        """Render a per-stage + total token/cost report for logging."""
        def _tok(value: int | None) -> str:
            return str(value) if value is not None else "n/a"

        def _usd(value: float | None) -> str:
            return f"${value:.6f}" if value is not None else "n/a"

        lines = ["Token/cost usage by stage:"]
        if not self._records:
            lines.append("  (no paid API calls were recorded)")
        for r in self._records:
            lines.append(
                f"  {r.stage}: model={r.model} "
                f"prompt={_tok(r.prompt_tokens)} completion={_tok(r.completion_tokens)} "
                f"total={_tok(r.total_tokens)} cost={_usd(r.cost_usd)}"
                + (f" ({r.detail})" if r.detail else "")
            )
        total_cost = self.total_cost_usd()
        lines.append(
            f"  TOTAL: tokens={self.total_tokens()} cost={_usd(total_cost)}"
            + ("" if total_cost is not None else " (no per-call cost reported by the API)")
        )
        return "\n".join(lines)
