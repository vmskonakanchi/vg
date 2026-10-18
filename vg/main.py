"""CLI and orchestration for the VG pipeline.

Primary application file. Holds argparse commands (produce/research/render/
voice), both human approval gates, job-directory lifecycle, sequential
orchestration, FFmpeg assembly, final validation, the FFmpeg precondition
check, config loading, and dry-run. No research, animation-generation, or TTS
logic; no data-model definitions (those live in models.py).

The argparse command surface and argument validation live in `build_parser`
and `main` (task 14.1). The run_* orchestration bodies (dry-run/ordering,
produce pipeline, resume commands) are implemented by tasks 14.2-14.4; until
then the run_* entry points are thin stubs raising NotImplementedError.
"""
import argparse
import hashlib
import inspect
import io
import json
import os
import py_compile
import re
import select
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Callable, Protocol, TextIO

from pydantic import TypeAdapter, ValidationError

from .models import (
    AssemblyResult,
    AudioGateDecision,
    AudioGateResult,
    Config,
    ConfigError,
    CostTracker,
    FinalValidation,
    GateOutcome,
    JobPaths,
    RenderReport,
    ResearchConnectivity,
    ResearchResult,
    Script,
    Source,
    UsageRecord,
    VideoGateDecision,
    VideoGateResult,
    VoiceReport,
    configure_logging,
)

import logging

# Package logger for pipeline progress + token/cost accounting. configure_logging
# (called from main() per the LOG_LEVEL setting) attaches the handler/level and
# the secret-redacting filter; module code just logs to this child.
logger = logging.getLogger("vg.pipeline")


def _record_llm_usage(tracker: CostTracker | None, stage: str, model: str, provider: object) -> None:
    """Record the provider's most recent LLM call usage onto ``tracker``.

    The OpenRouter LLM provider stashes the last chat call's token/cost usage on
    ``provider.last_usage`` (a plain dict, or None when unavailable). This maps
    it to a :class:`~vg.models.UsageRecord` for ``stage`` and logs a one-line
    per-stage summary at INFO. A missing/empty usage still records the stage (so
    the final report lists every paid stage) with ``n/a`` token/cost fields.
    """
    if tracker is None:
        return
    usage = getattr(provider, "last_usage", None) or {}
    record = UsageRecord(
        stage=stage,
        model=model,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        total_tokens=usage.get("total_tokens"),
        cost_usd=usage.get("cost"),
    )
    tracker.record(record)
    cost = f"${record.cost_usd:.6f}" if record.cost_usd is not None else "n/a"
    logger.info(
        "stage %s usage: tokens=%s cost=%s (model=%s)",
        stage,
        record.total_tokens if record.total_tokens is not None else "n/a",
        cost,
        model,
    )


# Upper bound on the slug portion of a Job_Id so directory names stay scannable
# and well within filesystem path limits.
_MAX_SLUG_LEN = 60
# Fallback slug when a topic has no slug-able characters (e.g. all punctuation).
_FALLBACK_SLUG = "topic"


def _slugify(topic: str) -> str:
    """Return a filesystem-safe, lowercase slug for ``topic`` (Req 10.1).

    Unicode is normalized and transliterated to ASCII where possible, any run
    of non-alphanumeric characters collapses to a single hyphen, the result is
    lowercased, trimmed of leading/trailing hyphens, and bounded in length.
    """
    # Decompose accents (e.g. "é" -> "e") and drop characters with no ASCII form.
    normalized = unicodedata.normalize("NFKD", topic)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    # Collapse every non-alphanumeric run into a single hyphen.
    slug = re.sub(r"[^A-Za-z0-9]+", "-", ascii_text).strip("-").lower()
    # Bound length, then re-trim in case the cut landed on a hyphen boundary.
    slug = slug[:_MAX_SLUG_LEN].strip("-")
    return slug or _FALLBACK_SLUG


def mint_job_id(topic: str) -> str:
    """Mint a unique, scannable Job_Id of ``"<UTC-timestamp>-<topic-slug>"`` (Req 10.1).

    The UTC timestamp (e.g. ``20250514T101233Z``) guarantees ordering and
    uniqueness; the slug makes directories human-scannable.
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{_slugify(topic)}"


def resolve_job_paths(job_id: str, output_dir: Path) -> JobPaths:
    """Resolve all nine artifact paths under ``output_dir/<job_id>/`` (Req 10.2)."""
    root = output_dir / job_id
    return JobPaths(
        root=root,
        research_md=root / "research.md",
        sources_json=root / "sources.json",
        script_json=root / "script.json",
        animation_py=root / "animation.py",
        video_silent=root / "video_silent.mp4",
        render_report=root / "render_report.json",
        voiceover_wav=root / "voiceover.wav",
        voice_report=root / "voice_report.json",
        final_mp4=root / "final.mp4",
        thumbnail_png=root / "thumbnail.png",
        description_md=root / "description.md",
        guidelines_txt=root / "guidelines.txt",
    )


# --------------------------------------------------------------------------- #
# Artifact validity and resume reuse (Req 10.3, 10.4, 10.5, 10.6)
# --------------------------------------------------------------------------- #


class ArtifactKind(str, Enum):
    """Declared on-disk format of a job artifact (Req 10.3).

    The validity rule for an artifact is a function of its declared format:
    JSON artifacts must parse as JSON *and* validate against their Pydantic
    model; media artifacts must decode via ffprobe; text/python artifacts must
    be non-empty and parseable in their format.
    """

    JSON_MODEL = "json-with-model"   # parses as JSON and validates against a Pydantic model
    TEXT = "text"                    # non-empty UTF-8 text (e.g. research.md)
    PYTHON = "python"                # non-empty, py_compile-parseable Python source
    MEDIA_VIDEO = "media-video"      # decodes as video via ffprobe
    MEDIA_AUDIO = "media-audio"      # decodes as audio via ffprobe


# Validators for JSON_MODEL artifacts, keyed on JobPaths field name. Each is a
# Pydantic adapter that raises ValidationError if the parsed JSON does not match
# the declared schema (sources.json is a list[Source]; the reports/script are
# single models).
_JSON_MODEL_ADAPTERS: dict[str, TypeAdapter] = {
    "sources_json": TypeAdapter(list[Source]),       # sources.json -> list[Source]
    "script_json": TypeAdapter(Script),              # script.json -> Script
    "render_report": TypeAdapter(RenderReport),      # render_report.json -> RenderReport
    "voice_report": TypeAdapter(VoiceReport),        # voice_report.json -> VoiceReport
}

# Declared format of every artifact, keyed on JobPaths field name (Req 10.3).
# Drives is_valid: the field name selects which parse/validate/decode rule runs.
_ARTIFACT_KINDS: dict[str, ArtifactKind] = {
    "research_md": ArtifactKind.TEXT,                # non-empty markdown prose
    "sources_json": ArtifactKind.JSON_MODEL,         # list[Source]
    "script_json": ArtifactKind.JSON_MODEL,          # Script
    "animation_py": ArtifactKind.PYTHON,             # Manim scene source
    "video_silent": ArtifactKind.MEDIA_VIDEO,        # silent render
    "render_report": ArtifactKind.JSON_MODEL,        # RenderReport
    "voiceover_wav": ArtifactKind.MEDIA_AUDIO,       # synthesized narration
    "voice_report": ArtifactKind.JSON_MODEL,         # VoiceReport
    "final_mp4": ArtifactKind.MEDIA_VIDEO,           # assembled output
}


class ResumeError(RuntimeError):
    """Raised when a required upstream artifact is missing or invalid on resume.

    Names the specific offending artifact (Req 10.6). Carries the failing
    artifact's path so callers can report it precisely without regenerating or
    deleting any existing artifacts.
    """

    def __init__(self, field: str, path: Path, reason: str) -> None:
        self.field = field          # JobPaths field name of the failing artifact
        self.path = path            # resolved path of the failing artifact
        self.reason = reason        # "missing" or "invalid"
        super().__init__(
            f"Required upstream artifact {field!r} ({path}) is {reason}; "
            f"cannot resume. Existing artifacts are preserved."
        )


@dataclass
class UpstreamCheck:
    """Outcome of a resume upstream-artifact check (Req 10.5, 10.6)."""

    ok: bool                        # all required upstream artifacts are valid
    reused: list[str]               # field names reused (valid, in pipeline order)
    failed_field: str | None        # first missing/invalid artifact, or None
    failed_path: Path | None        # resolved path of the first failure, or None
    reason: str | None              # "missing" or "invalid" for the first failure


def _ffprobe_decodes(path: Path, want_stream: str) -> bool:
    """Return whether ``path`` decodes and carries at least one ``want_stream``.

    Uses ``ffprobe`` (argument list, never a shell string) to confirm the media
    file is readable and contains a stream of the requested codec type
    (``"video"`` or ``"audio"``). ffprobe reads container/stream metadata rather
    than fully decoding, so this stays fast even for large files (Req 9.5).

    If ffprobe is not resolvable on PATH, the file cannot be confirmed to
    decode, so this returns ``False`` (the artifact is treated as invalid rather
    than optimistically assumed good).
    """
    if shutil.which("ffprobe") is None:
        # ffprobe unavailable: we cannot confirm the media decodes, so treat the
        # artifact as not-valid. (The FFmpeg precondition check, Req 12, is the
        # dedicated place to fail loudly on a missing toolchain.)
        return False
    try:
        completed = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", want_stream[0],   # "v" for video, "a" for audio
                "-show_entries", "stream=codec_type",
                "-of", "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=60,                               # metadata read; bounded (Req 9.5)
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    if completed.returncode != 0:
        return False
    try:
        probed = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError:
        return False
    streams = probed.get("streams") or []
    return any(stream.get("codec_type") == want_stream for stream in streams)


def is_valid(path: Path, kind: ArtifactKind) -> bool:
    """Return whether the artifact at ``path`` is valid for its declared ``kind``.

    An artifact is valid iff it exists, is non-empty, and parses in its declared
    format (Req 10.3):

    - ``JSON_MODEL``: parses as JSON *and* validates against its Pydantic model.
    - ``TEXT``: exists and is non-empty.
    - ``PYTHON``: exists, is non-empty, and ``py_compile`` parses it.
    - ``MEDIA_VIDEO`` / ``MEDIA_AUDIO``: decodes via ffprobe with a matching
      stream. If ffprobe is unavailable, the media cannot be confirmed to decode
      and is treated as invalid.

    Any missing file, empty file, or parse/validate/decode failure yields
    ``False``. This function never raises for a bad artifact.
    """
    # Missing or non-regular file is never valid.
    if not path.is_file():
        return False
    try:
        size = path.stat().st_size
    except OSError:
        return False
    # Empty file is never valid, regardless of declared format.
    if size == 0:
        return False

    if kind is ArtifactKind.TEXT:
        # Non-empty regular file already established above.
        return True

    if kind is ArtifactKind.JSON_MODEL:
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return False
        try:
            parsed = json.loads(raw)                  # must parse as JSON first
        except json.JSONDecodeError:
            return False
        adapter = _adapter_for_filename(path.name)
        if adapter is None:
            # Unknown JSON artifact: parsing as JSON is the best we can declare.
            return True
        try:
            adapter.validate_python(parsed)           # must validate against its model
        except ValidationError:
            return False
        return True

    if kind is ArtifactKind.PYTHON:
        try:
            # py_compile parses and byte-compiles; doraise surfaces syntax errors.
            py_compile.compile(str(path), doraise=True)
        except (py_compile.PyCompileError, OSError, SyntaxError, ValueError):
            return False
        return True

    if kind is ArtifactKind.MEDIA_VIDEO:
        return _ffprobe_decodes(path, "video")

    if kind is ArtifactKind.MEDIA_AUDIO:
        return _ffprobe_decodes(path, "audio")

    return False


def _adapter_for_filename(filename: str) -> TypeAdapter | None:
    """Resolve the Pydantic adapter for a JSON artifact by its filename."""
    return {
        "sources.json": _JSON_MODEL_ADAPTERS["sources_json"],
        "script.json": _JSON_MODEL_ADAPTERS["script_json"],
        "render_report.json": _JSON_MODEL_ADAPTERS["render_report"],
        "voice_report.json": _JSON_MODEL_ADAPTERS["voice_report"],
    }.get(filename)


def artifact_is_valid(job: JobPaths, field: str) -> bool:
    """Return whether the ``field`` artifact of ``job`` is valid (Req 10.3).

    ``field`` is a ``JobPaths`` field name (e.g. ``"script_json"``); its
    declared format is looked up in ``_ARTIFACT_KINDS``.
    """
    kind = _ARTIFACT_KINDS.get(field)
    if kind is None:
        raise ValueError(f"Unknown artifact field {field!r}")
    return is_valid(getattr(job, field), kind)


def check_upstream(job: JobPaths, required: list[str]) -> UpstreamCheck:
    """Verify required upstream artifacts for resume, in pipeline order (Req 10.5, 10.6).

    Iterates ``required`` (``JobPaths`` field names, listed in pipeline order),
    reusing each valid artifact and stopping at the first missing or invalid one
    without touching any file on disk. The returned ``UpstreamCheck`` names the
    first failure (field, path, and whether it was missing or invalid) so the
    caller can report it precisely while preserving every existing artifact.

    This function is read-only: it never creates, deletes, or modifies any
    artifact (Req 10.6).
    """
    reused: list[str] = []
    for field in required:
        path = getattr(job, field)
        if artifact_is_valid(job, field):
            reused.append(field)                      # valid upstream artifact is reused as-is
            continue
        # First missing/invalid upstream artifact: stop and name it.
        reason = "missing" if not path.is_file() else "invalid"
        return UpstreamCheck(
            ok=False,
            reused=reused,
            failed_field=field,
            failed_path=path,
            reason=reason,
        )
    return UpstreamCheck(ok=True, reused=reused, failed_field=None, failed_path=None, reason=None)


def require_upstream(job: JobPaths, required: list[str]) -> list[str]:
    """Like :func:`check_upstream` but raise :class:`ResumeError` on first failure.

    Returns the list of reused (valid) artifact field names when every required
    upstream artifact is valid. Raises ``ResumeError`` naming the specific
    missing/invalid artifact otherwise, preserving existing artifacts (Req 10.6).
    """
    result = check_upstream(job, required)
    if not result.ok:
        assert result.failed_field is not None and result.failed_path is not None
        raise ResumeError(result.failed_field, result.failed_path, result.reason or "invalid")
    return result.reused


# --------------------------------------------------------------------------- #
# Human gate: shared normalization + classification (Req 4.2, 4.8, 4.9, 6.2, 6.6)
# --------------------------------------------------------------------------- #

# The only three recognized Approval_Decision values, compared after trimming
# whitespace and uppercasing the raw input (Req 4.2, 6.2).
_VALID_DECISIONS = frozenset({"APPROVE", "REVISE", "REJECT"})


def classify_gate_input(raw: str | None) -> GateOutcome:
    """Normalize and classify a raw gate response into a ``GateOutcome`` (Req 4.2, 6.2).

    Both human gates share this one pure routine. It trims leading/trailing
    whitespace and uppercase-compares the result against the recognized
    decisions:

    - ``APPROVE`` / ``REVISE`` / ``REJECT`` (any casing, surrounding whitespace)
      classify to that exact decision.
    - ``None`` (no input captured at this layer), the empty string, and
      whitespace-only input classify to ``"INVALID"``.
    - Any other, unrecognized token classifies to ``"INVALID"``.

    Empty, whitespace-only, and unrecognized inputs are therefore NEVER an
    approval (Req 4.9, 6.6). ``TIMEOUT`` is set by the prompting layer, not here;
    this function has no concept of elapsed time. ``feedback`` is always ``None``
    here - capturing REVISE feedback belongs to the video-gate flow (task 11.3).
    """
    # None means "no input captured" at this layer; it is never an approval.
    if raw is None:
        return GateOutcome(decision="INVALID", feedback=None)
    # Trim surrounding whitespace, then uppercase for case-insensitive compare.
    normalized = raw.strip().upper()
    # Empty / whitespace-only collapses to "" here and is never an approval.
    if normalized in _VALID_DECISIONS:
        return GateOutcome(decision=normalized, feedback=None)
    # Empty, whitespace-only, or any unrecognized token -> INVALID (never approval).
    return GateOutcome(decision="INVALID", feedback=None)


def _readline_with_timeout(stream: TextIO, timeout_s: float) -> str | None:
    """Read one line from ``stream`` within ``timeout_s`` seconds.

    Returns the line (including any trailing newline) if input arrived in time,
    or ``None`` if the timeout elapsed first (which the caller maps to TIMEOUT).
    An EOF (closed stream) also returns ``None`` since no decision was captured.

    This is factored out as a tiny, side-effect-light helper so tests can
    monkeypatch it to simulate timely input, timeouts, and EOF without real
    blocking I/O.
    """
    # select() waits until the stream is readable or the timeout expires.
    try:
        ready, _, _ = select.select([stream], [], [], timeout_s)
        if not ready:
            return None                                   # timed out: no input captured
    except (io.UnsupportedOperation, ValueError, OSError):
        # In-memory stream (e.g. io.StringIO) without a file descriptor; read directly
        pass
    line = stream.readline()
    if line == "":
        return None                                   # EOF: stream closed, no decision
    return line


def prompt_gate(
    prompt: str,
    timeout_s: int,
    *,
    stream: TextIO | None = None,
    reader: Callable[[TextIO, float], str | None] | None = None,
) -> GateOutcome:
    """Prompt for a gate decision and classify the response (Req 4.2, 4.8, 6.2, 6.6).

    Writes ``prompt`` to stdout, then reads a single line with a ``timeout_s``
    budget. On timeout (no input in time) it returns a ``TIMEOUT`` outcome, which
    is never an approval (Req 4.8, 6.6). Otherwise it delegates to
    :func:`classify_gate_input` for normalization + classification.

    This is orchestration-level only: it owns prompting and the timeout read, and
    holds no business logic beyond classification. The ``stream`` and ``reader``
    seams exist so the timeout read can be monkeypatched in tests; by default it
    reads a timed line from stdin.
    """
    out = sys.stdout
    out.write(prompt)
    out.flush()
    source = stream if stream is not None else sys.stdin
    read = reader if reader is not None else _readline_with_timeout
    raw = read(source, timeout_s)
    if raw is None:
        # No input within the budget (or EOF): treat as TIMEOUT, never approval.
        return GateOutcome(decision="TIMEOUT", feedback=None)
    return classify_gate_input(raw)


# --------------------------------------------------------------------------- #
# Video approval gate flow (Req 4.1, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9)
# --------------------------------------------------------------------------- #

# The video gate's timeout budget (Req 4.8). The prompting layer treats "no
# input within this many seconds" as TIMEOUT, which is never an approval.
VIDEO_GATE_TIMEOUT_S = 300

# REVISE feedback must be 1 to 2000 characters to trigger a regenerate (Req 4.6).
# Feedback outside this range re-prompts without regenerating (Req 4.5).
_FEEDBACK_MIN_LEN = 1
_FEEDBACK_MAX_LEN = 2000

# Safety bound on consecutive non-terminal turns (INVALID re-requests and
# empty/over-long REVISE re-prompts) so a test driven by a finite injected input
# sequence can never spin forever. The SPEC behavior is to keep re-requesting on
# invalid input (Req 4.9); in practice a terminal decision (APPROVE/REJECT/
# timeout) always arrives first. This cap only guards against a misconfigured
# input seam and, if ever hit, is reported as a timeout (not an approval).
_MAX_GATE_ATTEMPTS = 1000


def _default_feedback_reader(stream: TextIO, timeout_s: float) -> str | None:
    """Read one line of REVISE feedback, reusing the timed-line reader.

    Factored out so the feedback-capture step shares the same timeout read as
    the decision prompt and so tests can inject their own feedback source
    without real stdin. Returns the raw line (newline included) or ``None`` on
    timeout/EOF.
    """
    return _readline_with_timeout(stream, timeout_s)


def video_approval_gate(
    video_path: Path,
    *,
    timeout_s: int = VIDEO_GATE_TIMEOUT_S,
    stream: TextIO | None = None,
    prompt_fn: Callable[..., GateOutcome] = prompt_gate,
    feedback_reader: Callable[[TextIO, float], str | None] | None = None,
    out: TextIO | None = None,
) -> VideoGateResult:
    """Run the human VIDEO approval gate and return a terminal outcome (Req 4).

    Displays the ABSOLUTE path of the silent video and requests an
    Approval_Decision (Req 4.1), then loops on the decision until a terminal
    outcome is reached, returning a :class:`VideoGateResult` that tells the
    orchestrator what to do next. This function is orchestration-level and
    deliberately performs NO generation, research, rendering, or TTS: in
    particular it NEVER invokes the Voice_Module while awaiting a decision
    (Req 4.3). It only classifies input and returns an instruction.

    Decision handling (all classification via :func:`prompt_gate`):

    - ``APPROVE`` -> ``APPROVED``: orchestrator proceeds to voiceover (Req 4.4).
    - ``REJECT`` -> ``REJECTED``: stop the pipeline, artifacts left untouched,
      with a rejection message (Req 4.7).
    - ``TIMEOUT`` -> ``TIMED_OUT``: no response within ``timeout_s`` (default
      300 s, Req 4.8); treated as not approved, with a timeout message. Does
      NOT proceed to voiceover.
    - ``INVALID`` (empty / whitespace-only / unrecognized) -> re-request the
      decision; loop again without regenerating (Req 4.9).
    - ``REVISE`` -> capture one line of feedback:
        * feedback of 1-2000 characters -> ``REGENERATE`` carrying that
          feedback, instructing the orchestrator to regenerate the animation and
          silent video (Req 4.6);
        * no feedback (empty / whitespace-only / timeout / EOF) or feedback
          outside 1-2000 characters -> re-prompt for the decision WITHOUT
          regenerating (Req 4.5).

    Seams: ``prompt_fn`` (defaults to :func:`prompt_gate`) classifies each
    decision; ``feedback_reader`` reads the REVISE feedback line (defaults to the
    same timed-line reader used for decisions); ``stream`` and ``out`` are the
    input/output streams. These let tests drive a finite injected input sequence
    with no real stdin. ``_MAX_GATE_ATTEMPTS`` bounds consecutive non-terminal
    turns purely as an anti-infinite-loop safeguard for tests.

    Feedback length is measured on the raw line with its trailing newline
    stripped (so a plain ``"\\n"`` is empty feedback), but internal whitespace is
    preserved; the recorded feedback is the newline-stripped line verbatim.
    """
    sink = out if out is not None else sys.stdout
    source = stream if stream is not None else sys.stdin
    read_feedback = feedback_reader if feedback_reader is not None else _default_feedback_reader

    # Req 4.1: display the ABSOLUTE video file path with the decision request.
    absolute = video_path.resolve()
    prompt = (
        f"Silent video ready for review: {absolute}\n"
        "Approve this video? Enter APPROVE, REVISE, or REJECT: "
    )

    for _ in range(_MAX_GATE_ATTEMPTS):
        outcome = prompt_fn(prompt, timeout_s, stream=source)
        decision = outcome.decision

        if decision == "APPROVE":
            # Req 4.4: proceed to voiceover. The gate itself does not call it.
            return VideoGateResult(decision=VideoGateDecision.APPROVED)

        if decision == "REJECT":
            # Req 4.7: stop; artifacts left on disk unmodified; show a message.
            message = "Video rejected. Pipeline stopped; existing artifacts preserved."
            sink.write(message + "\n")
            sink.flush()
            return VideoGateResult(decision=VideoGateDecision.REJECTED, message=message)

        if decision == "TIMEOUT":
            # Req 4.8: not approved; do NOT proceed to voiceover; show a message.
            message = (
                f"No response within {timeout_s} seconds at the video gate; "
                "treated as not approved. Pipeline stopped."
            )
            sink.write(message + "\n")
            sink.flush()
            return VideoGateResult(decision=VideoGateDecision.TIMED_OUT, message=message)

        if decision == "REVISE":
            # Capture one line of feedback for the revision.
            sink.write("Enter revision feedback (1-2000 characters): ")
            sink.flush()
            raw = read_feedback(source, timeout_s)
            feedback = None if raw is None else raw.rstrip("\n")
            if feedback is not None and _FEEDBACK_MIN_LEN <= len(feedback) <= _FEEDBACK_MAX_LEN:
                # Req 4.6: valid feedback -> record it and regenerate.
                return VideoGateResult(
                    decision=VideoGateDecision.REGENERATE,
                    feedback=feedback,
                )
            # Req 4.5: REVISE without usable feedback -> re-prompt WITHOUT
            # regenerating. (No feedback, or feedback outside 1-2000 chars.)
            sink.write(
                "No usable feedback provided (must be 1-2000 characters); "
                "re-requesting a decision without regenerating.\n"
            )
            sink.flush()
            continue

        # Req 4.9: INVALID (empty / whitespace-only / unrecognized) -> re-request
        # the decision; never an approval, never a regenerate.
        sink.write("Unrecognized decision; please enter APPROVE, REVISE, or REJECT.\n")
        sink.flush()

    # Anti-infinite-loop safeguard only: a terminal decision normally always
    # arrives first. Treat an exhausted loop as not approved (never an approval).
    message = "Video gate did not reach a decision; treated as not approved."
    sink.write(message + "\n")
    sink.flush()
    return VideoGateResult(decision=VideoGateDecision.TIMED_OUT, message=message)


# --------------------------------------------------------------------------- #
# Audio approval gate flow (Req 6.3, 6.4, 6.5, 6.6, 6.7)
# --------------------------------------------------------------------------- #

# The audio gate's timeout budget (Req 6.6). The prompting layer treats "no
# input within this many seconds" as TIMEOUT, which is never an approval.
AUDIO_GATE_TIMEOUT_S = 120

# The maximum number of voiceover REGENERATION cycles before the gate gives up
# without an APPROVE (Req 6.5, 6.7). A regeneration is only consumed by a
# REVISE/REJECT decision; a TIMEOUT/INVALID merely re-requests the decision and
# does NOT consume a cycle (Req 6.6).
AUDIO_GATE_MAX_CYCLES = 3

# Safety bound on consecutive non-terminal RE-REQUEST turns (TIMEOUT/INVALID)
# *within a single decision round* so a test driven by a finite injected input
# sequence can never spin forever. The SPEC behavior is to keep re-requesting on
# timeout/invalid input (Req 6.6); in practice a decision (APPROVE/REVISE/
# REJECT) always arrives first. This cap only guards against a misconfigured
# input seam and, if ever hit, is treated as not approved (never an approval).
_MAX_AUDIO_REREQUESTS = 1000


def audio_approval_gate(
    audio_path: Path,
    regenerate: Callable[[], Path],
    *,
    timeout_s: int = AUDIO_GATE_TIMEOUT_S,
    max_cycles: int = AUDIO_GATE_MAX_CYCLES,
    prompt_fn: Callable[..., GateOutcome] = prompt_gate,
    stream: TextIO | None = None,
    out: TextIO | None = None,
) -> AudioGateResult:
    """Run the human AUDIO approval gate and return a terminal outcome (Req 6).

    Called after the voiceover passes validation. Displays the ABSOLUTE path of
    the audio file and requests an Approval_Decision (Req 6.3), then drives the
    REVISE/REJECT regeneration loop itself - bounded at ``max_cycles`` (default
    3, Req 6.5) - and returns an :class:`AudioGateResult` telling the
    orchestrator what to do next. This function is orchestration-level and
    deliberately performs NO assembly: it NEVER invokes FFmpeg while awaiting a
    decision (Req 6.3). The only generation it triggers is voiceover
    regeneration, and only through the injected ``regenerate`` seam.

    The ``regenerate`` callable is the single seam for re-synthesizing the
    voiceover: when the user asks to revise/reject, the gate calls it, and it
    returns the path of the freshly generated audio. The gate keeps the audio
    path returned by the latest ``regenerate`` call as the "most recently
    generated audio" to preserve on exhaustion (Req 6.7). The gate does NOT call
    the Voice_Module directly - the orchestrator wires ``regenerate`` to it.

    Decision handling (all classification via :func:`prompt_gate`):

    - ``APPROVE`` -> :class:`AudioGateResult` ``APPROVED``: orchestrator proceeds
      to FFmpeg assembly (Req 6.4). ``cycles_used`` reflects how many
      regenerations happened before this approval.
    - ``REVISE`` or ``REJECT`` -> consume ONE regeneration cycle: if cycles
      remain, call ``regenerate()`` (which returns the new audio path) and
      request a fresh decision (Req 6.5); otherwise the maximum is reached.
    - ``TIMEOUT`` (no response within ``timeout_s``, default 120 s) or
      ``INVALID`` (empty / whitespace-only / unrecognized) -> treated as NOT
      approved; assembly is not invoked; the decision is RE-REQUESTED with an
      indication the previous input was not accepted, and this does NOT consume
      a regeneration cycle (Req 6.6). This is the crucial distinction from
      REVISE/REJECT: a re-request is not a regeneration.
    - After the ``max_cycles``-th regeneration the user still gets one final
      decision round on that latest audio: an APPROVE there is honored
      (``APPROVED``); any further REVISE/REJECT, with the cycle budget already
      exhausted, cannot regenerate again and terminates the gate.
    - When ``max_cycles`` regeneration cycles have been reached without an
      APPROVE -> terminate with :class:`AudioGateResult` ``NOT_OBTAINED`` and
      message ``"approval not obtained"``, carrying the most recently generated
      ``audio_path`` so the latest audio is preserved (Req 6.7). Assembly is
      never invoked.

    Cycle accounting (Req 6.5 vs 6.6):
      - ``cycles_used`` counts only REGENERATIONS (REVISE/REJECT that triggered
        a ``regenerate()`` call); it is bounded by ``max_cycles``.
      - TIMEOUT/INVALID re-requests are NOT counted toward ``cycles_used`` and
        are instead bounded by ``_MAX_AUDIO_REREQUESTS`` purely as an
        anti-infinite-loop safeguard for finite injected test inputs. If that
        safeguard is ever hit, the round is treated as not approved.

    Seams: ``prompt_fn`` (defaults to :func:`prompt_gate`) classifies each
    decision; ``regenerate`` re-synthesizes the voiceover; ``stream`` and ``out``
    are the input/output streams. These let tests drive a finite injected input
    sequence with a fake regenerate seam and no real stdin.
    """
    sink = out if out is not None else sys.stdout
    source = stream if stream is not None else sys.stdin

    # The most recently generated audio; starts as the just-validated file and
    # is replaced by each regenerate() result so exhaustion preserves the latest.
    latest_audio = audio_path
    cycles_used = 0

    # Outer loop over regeneration cycles. We allow one decision round for the
    # initial audio plus up to ``max_cycles`` further rounds after regenerations.
    while True:
        absolute = latest_audio.resolve()
        prompt = (
            f"Voiceover ready for review: {absolute}\n"
            "Approve this audio? Enter APPROVE, REVISE, or REJECT: "
        )

        # Inner loop: request a decision, re-requesting on TIMEOUT/INVALID
        # WITHOUT consuming a regeneration cycle (Req 6.6). A terminal decision
        # for this round (APPROVE / REVISE / REJECT) breaks out below.
        decision: str | None = None
        for _ in range(_MAX_AUDIO_REREQUESTS):
            outcome = prompt_fn(prompt, timeout_s, stream=source)
            if outcome.decision in ("APPROVE", "REVISE", "REJECT"):
                decision = outcome.decision
                break
            # Req 6.6: TIMEOUT / INVALID -> not approved, do NOT invoke assembly,
            # re-request with an indication the previous input was not accepted.
            # This does NOT consume a regeneration cycle.
            if outcome.decision == "TIMEOUT":
                sink.write(
                    f"No response within {timeout_s} seconds; the previous input "
                    "was not accepted. Please re-enter APPROVE, REVISE, or REJECT.\n"
                )
            else:
                sink.write(
                    "Previous input was not accepted (empty or unrecognized). "
                    "Please re-enter APPROVE, REVISE, or REJECT.\n"
                )
            sink.flush()

        if decision == "APPROVE":
            # Req 6.4: approved -> orchestrator proceeds to assembly. The gate
            # itself never invokes FFmpeg.
            return AudioGateResult(
                decision=AudioGateDecision.APPROVED,
                audio_path=latest_audio,
                cycles_used=cycles_used,
            )

        if decision in ("REVISE", "REJECT"):
            # Req 6.5: a revise/reject consumes one regeneration cycle. If the
            # maximum has already been reached, we exhaust below instead.
            if cycles_used >= max_cycles:
                break
            # Regenerate the voiceover via the injected seam and keep the newest
            # audio path as the latest-preserved file (Req 6.7).
            latest_audio = regenerate()
            cycles_used += 1
            sink.write(
                f"Regenerated voiceover (cycle {cycles_used} of {max_cycles}).\n"
            )
            sink.flush()
            continue

        # decision is None: the re-request safeguard was exhausted within a
        # single round without any decision. Treat as not approved and stop.
        break

    # Req 6.7: the maximum regeneration cycles were reached without an APPROVE
    # (or the re-request safeguard tripped). Do NOT invoke assembly; return an
    # "approval not obtained" error, preserving the most recently generated
    # audio file for inspection.
    message = "approval not obtained"
    sink.write(
        f"Audio approval not obtained after {cycles_used} regeneration cycle(s); "
        f"assembly will not run. Latest audio preserved at {latest_audio.resolve()}.\n"
    )
    sink.flush()
    return AudioGateResult(
        decision=AudioGateDecision.NOT_OBTAINED,
        audio_path=latest_audio,
        message=message,
        cycles_used=cycles_used,
    )


# --------------------------------------------------------------------------- #
# FFmpeg precondition check (Req 12.1, 12.2, 12.3)
# --------------------------------------------------------------------------- #


def check_ffmpeg_available(timeout_s: int = 5) -> bool:
    """Return whether an FFmpeg executable is usable on PATH (Req 12.1, 12.2, 12.3).

    Runs *before any other command processing* for FFmpeg-dependent commands.
    FFmpeg is considered available only when both:

    1. ``shutil.which("ffmpeg")`` resolves an executable on PATH, and
    2. a bounded ``ffmpeg -version`` probe (argument list, never a shell string)
       completes successfully (exit 0) within ``timeout_s`` seconds.

    Because downstream work (assembly via FFmpeg, media validation via ffprobe)
    needs the whole toolchain, ``ffprobe`` is resolved on PATH too; a missing
    ``ffprobe`` makes the precondition fail just like a missing ``ffmpeg``.

    Any of the following yields ``False`` so the caller terminates before any
    assembly work and reports that FFmpeg must be installed as a prerequisite:

    - ``ffmpeg`` or ``ffprobe`` is not resolvable on PATH (Req 12.2).
    - the version probe does not complete within ``timeout_s`` — a non-completing
      check is treated as unavailable (Req 12.3).
    - the probe raises ``OSError`` (e.g. the resolved path is not executable) or
      exits non-zero.

    This function is fast and side-effect-free: ``ffmpeg -version`` only prints
    build information and does no media work.
    """
    # Both the ffmpeg assembler and the ffprobe media checks are required, so a
    # missing ffprobe is as fatal as a missing ffmpeg (Req 12.2).
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        return False
    try:
        completed = subprocess.run(
            ["ffmpeg", "-version"],                   # argument list, never a shell string
            capture_output=True,
            text=True,
            timeout=timeout_s,                        # bounded; non-completion => unavailable (Req 12.3)
        )
    except (subprocess.TimeoutExpired, OSError):
        # TimeoutExpired: did not complete in time -> treat as unavailable (Req 12.3).
        # OSError: resolved path not executable / spawn failed -> unavailable (Req 12.2).
        return False
    # A non-zero exit means the probe did not confirm a working FFmpeg.
    return completed.returncode == 0


# --------------------------------------------------------------------------- #
# Duration-sync check and FFmpeg assembly (Req 8.1-8.8)
# --------------------------------------------------------------------------- #


def probe_duration(path: Path, timeout_s: int = 60) -> float | None:
    """Return the container duration of ``path`` in seconds, or ``None``.

    Uses ``ffprobe`` (argument list, never a shell string) to read the media
    container's ``format.duration`` field (Req 8.4). ffprobe reads metadata
    rather than fully decoding, so this stays fast even for large files.

    Returns ``None`` when the duration cannot be determined: ffprobe is not on
    PATH, the probe fails / times out, the output does not parse, or the
    duration field is absent or non-numeric. Callers treat a ``None`` here as an
    inability to measure, not as a zero-length file.

    This is factored out as its own seam so the duration measurement can be
    monkeypatched in tests without spawning a real ffprobe.
    """
    if shutil.which("ffprobe") is None:
        return None
    try:
        completed = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration",
                "-of", "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,                        # metadata read; bounded
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if completed.returncode != 0:
        return None
    try:
        probed = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError:
        return None
    raw = (probed.get("format") or {}).get("duration")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def build_atempo_filter(speed: float) -> str:
    """Build an FFmpeg atempo audio filter string for pitch-preserved retiming."""
    if speed <= 0:
        raise ValueError(f"audio speed must be positive, got {speed}")
    filters = []
    current = speed
    while current < 0.5:
        filters.append("atempo=0.5")
        current /= 0.5
    while current > 2.0:
        filters.append("atempo=2.0")
        current /= 2.0
    filters.append(f"atempo={current:.4f}".rstrip("0").rstrip("."))
    return ",".join(filters)


def prompt_assembly_sync(
    video_duration: float,
    narration_duration: float,
    *,
    stream: TextIO | None = None,
    out: TextIO | None = None,
    reader: Callable[[TextIO, float], str | None] | None = None,
    timeout_s: float = 60.0,
) -> tuple[float | None, str]:
    """Interactively prompt for assembly audio-video duration sync choices."""
    sink = out if out is not None else sys.stdout
    source = stream if stream is not None else sys.stdin
    read = reader if reader is not None else _readline_with_timeout

    delta = narration_duration - video_duration
    suggested_speed = narration_duration / video_duration if video_duration > 0 else 1.0

    sink.write("\n==================== ASSEMBLY SYNC CONTROLS ====================\n")
    sink.write(f"Video duration:      {video_duration:.2f}s  (video_silent.mp4)\n")
    sink.write(f"Voiceover duration:  {narration_duration:.2f}s  (voiceover.wav)\n")
    sink.write(
        f"Duration difference: {abs(delta):.2f}s "
        f"({'voiceover finishes earlier' if delta < 0 else 'voiceover is longer'})\n\n"
    )
    sink.write("Options:\n")
    sink.write(
        f"  [1] Stretch/slow voiceover to match video (speed: {suggested_speed:.2f}x, pitch-preserved)\n"
    )
    sink.write("  [2] Pad trailing silence to end of video\n")
    sink.write("  [3] Custom voiceover speed (e.g. enter 0.85)\n")
    sink.write("  [4] Proceed as-is (strict sync check)\n")
    sink.write(f"Select option [1-4] or enter speed (default: [1]): ")
    sink.flush()

    raw = read(source, timeout_s)
    if raw is None or not raw.strip():
        if abs(delta) > 0.5:
            sink.write(f"Defaulting to stretch ({suggested_speed:.2f}x)\n")
            sink.flush()
            return suggested_speed, "stretch"
        return None, "exact"

    choice = raw.strip().lower()
    if choice in ("1", "stretch", "s"):
        return suggested_speed, "stretch"
    if choice in ("2", "pad", "p"):
        return None, "pad"
    if choice in ("4", "exact", "e"):
        return None, "exact"

    if choice in ("3", "custom"):
        sink.write("Enter custom audio speed multiplier (0.5 to 2.0): ")
        sink.flush()
        custom_raw = read(source, timeout_s)
        if custom_raw and custom_raw.strip():
            try:
                speed = float(custom_raw.strip())
                if 0.5 <= speed <= 2.0:
                    return speed, "custom"
            except ValueError:
                pass
        sink.write("Invalid speed; defaulting to stretch.\n")
        sink.flush()
        return suggested_speed, "stretch"

    try:
        speed = float(choice)
        if 0.5 <= speed <= 2.0:
            return speed, "custom"
    except ValueError:
        pass

    sink.write("Unrecognized input; proceeding as-is.\n")
    sink.flush()
    return None, "exact"


def assemble(
    job: JobPaths,
    sync_tolerance_s: float,
    *,
    audio_speed: float | None = None,
    sync_mode: str = "exact",
) -> AssemblyResult:
    """Combine the silent video and narration into ``final.mp4`` (Req 8.1-8.8).

    Assumes the FFmpeg precondition (:func:`check_ffmpeg_available`, Req 12) has
    already been checked by the caller, but still fails cleanly on any
    subprocess error.

    Steps:

    1. Measure narration (``voiceover.wav``) and video (``video_silent.mp4``)
       durations via :func:`probe_duration` (Req 8.4). If either cannot be
       measured, stop without assembling and report the mismatch.
    2. If ``audio_speed`` or ``sync_mode="stretch"`` is set, adjust narration
       speed via FFmpeg's pitch-preserving ``atempo`` filter and scale duration.
       If the absolute duration difference is within ``sync_tolerance_s``
       (default 2.0, configurable), proceed; otherwise STOP and report the
       mismatch WITHOUT truncating narration (Req 8.5, 8.6).
    3. Invoke FFmpeg via a subprocess ARGUMENT LIST (never a shell string) with
       explicit stream maps (``-map 0:v:0`` / ``-map 1:a:0``), ``-c:v copy`` to
       preserve the source resolution and frame rate exactly (Req 8.2), and
       ``-c:a aac`` for audio; narration is not retimed/stretched unless requested.
    4. On a non-zero FFmpeg exit (or spawn failure/timeout) STOP, report the
       assembly failure, preserve the input files, and do NOT report success
       (Req 8.7).
    5. On success, the combined output is written to ``final.mp4`` (Req 8.8) and
       an ``AssemblyResult(success=True, output_path=job.final_mp4)`` is returned.
    """
    # --- Step 1: measure durations (Req 8.4) ---
    video_duration = probe_duration(job.video_silent)
    narration_duration = probe_duration(job.voiceover_wav)
    if video_duration is None or narration_duration is None:
        # Cannot measure one or both durations: do not assemble; inputs untouched.
        missing = []
        if video_duration is None:
            missing.append(str(job.video_silent))
        if narration_duration is None:
            missing.append(str(job.voiceover_wav))
        return AssemblyResult(
            success=False,
            output_path=None,
            detail=(
                "Could not measure media duration for: "
                + ", ".join(missing)
                + "; assembly not attempted."
            ),
        )

    # --- Step 1b: resolve effective audio_speed and duration ---
    effective_speed = audio_speed
    if sync_mode == "stretch" and video_duration > 0:
        effective_speed = narration_duration / video_duration

    if effective_speed is not None and abs(effective_speed - 1.0) > 0.001:
        effective_narration_duration = narration_duration / effective_speed
    else:
        effective_speed = None
        effective_narration_duration = narration_duration

    # --- Step 2: duration-sync gate (Req 8.5, 8.6) ---
    if sync_mode == "pad" and effective_narration_duration < video_duration:
        diff = 0.0
    else:
        diff = abs(effective_narration_duration - video_duration)

    if diff > sync_tolerance_s:
        # Exceeds tolerance: stop and report WITHOUT truncating narration.
        return AssemblyResult(
            success=False,
            output_path=None,
            detail=(
                f"Duration mismatch: narration {effective_narration_duration:.3f}s vs "
                f"video {video_duration:.3f}s (|diff| {diff:.3f}s) exceeds "
                f"sync tolerance {sync_tolerance_s:.3f}s. Narration not truncated; "
                f"assembly not attempted."
            ),
        )

    # --- Step 3: FFmpeg assembly via argument list (Req 8.1, 8.2, 8.3) ---
    # No -shortest: the sync gate above governs length, never a silent cut (Req 8.6).
    audio_filters: list[str] = []
    if effective_speed is not None:
        audio_filters.append(build_atempo_filter(effective_speed))
    if sync_mode == "pad" and effective_narration_duration < video_duration:
        audio_filters.append("apad")

    args = [
        "ffmpeg",
        "-y",                               # overwrite any stale final.mp4
        "-i", str(job.video_silent),        # input 0: silent video
        "-i", str(job.voiceover_wav),       # input 1: narration audio
        "-map", "0:v:0",                    # explicit video stream map
        "-map", "1:a:0",                    # explicit audio stream map
        "-c:v", "copy",                     # preserve resolution/fps exactly (Req 8.2)
        "-c:a", "aac",                      # encode audio to AAC
    ]
    if audio_filters:
        args.extend(["-filter:a", ",".join(audio_filters)])
    args.append(str(job.final_mp4))
    try:
        completed = subprocess.run(
            args,                           # argument list, never a shell string (Req 8.1)
            capture_output=True,
            text=True,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        # Spawn failure / timeout: treat as assembly failure; inputs preserved.
        return AssemblyResult(
            success=False,
            output_path=None,
            detail=f"FFmpeg assembly could not run: {exc}",
        )

    # --- Step 4: non-zero exit -> stop, preserve inputs, no success (Req 8.7) ---
    if completed.returncode != 0:
        return AssemblyResult(
            success=False,
            output_path=None,
            detail=(
                f"FFmpeg assembly failed with exit code {completed.returncode}. "
                f"Input files preserved. "
                f"stderr: {(completed.stderr or '').strip()}"
            ),
        )

    # --- Step 5: success -> final.mp4 written (Req 8.8) ---
    return AssemblyResult(success=True, output_path=job.final_mp4, detail=None)


# --------------------------------------------------------------------------- #
# Final media validation (Req 9.1-9.5, 7.7)
# --------------------------------------------------------------------------- #

# The ordered checks final validation performs, used both to drive validation
# and to format the per-check report (Req 9.4, 7.7). Each entry is a stable name
# shown in the pass/fail report.
_FINAL_CHECK_EXISTS = "file exists"              # final.mp4 present at expected path (Req 9.1)
_FINAL_CHECK_NONEMPTY = "size > 0 bytes"         # size strictly greater than zero (Req 9.1)
_FINAL_CHECK_DECODES = "decodes as video"        # ffprobe can read the container (Req 9.2)
_FINAL_CHECK_VIDEO = "has video stream"          # >= 1 video stream (Req 9.2)
_FINAL_CHECK_AUDIO = "has audio stream"          # >= 1 audio stream (Req 9.2)

_FINAL_CHECK_ORDER = (
    _FINAL_CHECK_EXISTS,
    _FINAL_CHECK_NONEMPTY,
    _FINAL_CHECK_DECODES,
    _FINAL_CHECK_VIDEO,
    _FINAL_CHECK_AUDIO,
)


def _probe_stream_types(path: Path, timeout_s: int) -> list[str] | None:
    """Return the list of ``codec_type`` values for every stream in ``path``.

    Uses ``ffprobe`` (argument list, never a shell string) to list the codec
    type of each stream in the container. ffprobe reads stream metadata rather
    than fully decoding, so this stays fast even for files up to 2 GB and
    completes well within the bounded ``timeout_s`` budget (Req 9.5).

    Returns:
      - a list of codec-type strings (e.g. ``["video", "audio"]``) when the file
        decodes and its streams can be enumerated (the list may be empty if the
        container has no streams);
      - ``None`` when the media cannot be read at all: ffprobe is not on PATH,
        the probe fails / exits non-zero, the probe times out, or the output
        does not parse. Callers map a ``None`` to the "decodes as video" check
        failing (the file could not be decoded).
    """
    if shutil.which("ffprobe") is None:
        # ffprobe unavailable: we cannot confirm the file decodes (Req 9.2).
        return None
    try:
        completed = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "stream=codec_type",   # one codec_type per stream
                "-of", "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,                           # bounded; non-completion => fail (Req 9.5)
        )
    except (subprocess.TimeoutExpired, OSError):
        # TimeoutExpired: did not finish within the budget -> treat as no-decode.
        # OSError: spawn failure -> treat as no-decode.
        return None
    if completed.returncode != 0:
        return None
    try:
        probed = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError:
        return None
    streams = probed.get("streams")
    if not isinstance(streams, list):
        return None
    # Collect the codec types we can read; missing codec_type entries are ignored.
    return [stream.get("codec_type") for stream in streams if isinstance(stream, dict)]


def validate_final(path: Path, timeout_s: int = 60) -> FinalValidation:
    """Validate the assembled ``final.mp4`` before reporting pipeline success (Req 9).

    Runs the ordered checks of Requirement 9 against ``path`` and returns a
    structured :class:`FinalValidation`. This function performs the checks and
    returns the result only; printing the absolute path and the per-check pass
    report (Req 9.4, 7.7) is the caller's (orchestration's) job and is formatted
    by :func:`format_final_report`. Keeping validation side-effect-free makes it
    directly unit- and property-testable.

    Checks, in order, stopping at the first failure and naming it (Req 9.3):

    1. ``final.mp4`` exists at the expected path (Req 9.1).
    2. its size is strictly greater than 0 bytes (Req 9.1).
    3. it decodes as video (Req 9.2) — ffprobe can enumerate its streams.
    4. it has at least one video stream (Req 9.2).
    5. it has at least one audio stream (Req 9.2).

    On any failure, returns ``FinalValidation(success=False, ...)`` with
    ``detail`` naming the specific failing check and ``has_video_stream`` /
    ``has_audio_stream`` reflecting what was (or was not) observed, and never
    reports success (Req 9.3). On success, returns
    ``FinalValidation(success=True, has_video_stream=True, has_audio_stream=True,
    detail=None)``.

    Because ffprobe reads container/stream metadata rather than fully decoding,
    every check completes within the bounded ``timeout_s`` budget (default 60 s)
    even for files up to 2 GB; a probe that does not finish in time is treated as
    a decode failure naming the check (Req 9.5).
    """
    # --- Check 1: file exists at the expected path (Req 9.1) ---
    if not path.is_file():
        return FinalValidation(
            success=False,
            has_video_stream=False,
            has_audio_stream=False,
            detail=f"{_FINAL_CHECK_EXISTS} failed: {path} does not exist.",
        )

    # --- Check 2: size strictly greater than 0 bytes (Req 9.1) ---
    try:
        size = path.stat().st_size
    except OSError as exc:
        return FinalValidation(
            success=False,
            has_video_stream=False,
            has_audio_stream=False,
            detail=f"{_FINAL_CHECK_NONEMPTY} failed: cannot stat {path}: {exc}.",
        )
    if size == 0:
        return FinalValidation(
            success=False,
            has_video_stream=False,
            has_audio_stream=False,
            detail=f"{_FINAL_CHECK_NONEMPTY} failed: {path} is 0 bytes.",
        )

    # --- Check 3: decodes as video (ffprobe can enumerate streams) (Req 9.2) ---
    stream_types = _probe_stream_types(path, timeout_s)
    if stream_types is None:
        # Could not decode / enumerate streams within the budget (Req 9.3, 9.5).
        return FinalValidation(
            success=False,
            has_video_stream=False,
            has_audio_stream=False,
            detail=f"{_FINAL_CHECK_DECODES} failed: {path} did not decode within {timeout_s}s.",
        )

    has_video = "video" in stream_types
    has_audio = "audio" in stream_types

    # --- Check 4: at least one video stream (Req 9.2) ---
    if not has_video:
        return FinalValidation(
            success=False,
            has_video_stream=False,
            has_audio_stream=has_audio,
            detail=f"{_FINAL_CHECK_VIDEO} failed: no video stream found in {path}.",
        )

    # --- Check 5: at least one audio stream (Req 9.2) ---
    if not has_audio:
        return FinalValidation(
            success=False,
            has_video_stream=True,
            has_audio_stream=False,
            detail=f"{_FINAL_CHECK_AUDIO} failed: no audio stream found in {path}.",
        )

    # All checks passed (Req 9.2); the caller prints the path + report (Req 9.4).
    return FinalValidation(
        success=True,
        has_video_stream=True,
        has_audio_stream=True,
        detail=None,
    )


def format_final_report(path: Path, result: FinalValidation) -> str:
    """Format the human-readable final-validation report (Req 9.4, 7.7).

    This is a thin, side-effect-free formatting helper the orchestration layer
    uses to satisfy Req 9.4 (on success, print the absolute ``final.mp4`` path
    and a report listing each check with a pass result) and Req 7.7 (the report
    states the pass/fail result of each check). ``validate_final`` deliberately
    returns only the structured outcome; this function turns that outcome into
    the printable report, keeping validation logic and presentation separate.

    On success every check is listed as PASS. On failure the checks up to and
    including the failing one are listed, with the failing check marked FAIL and
    annotated with ``result.detail``; checks that never ran (because validation
    stopped at the first failure, Req 9.3) are omitted rather than guessed at.
    """
    # Absolute path is always reported so success means a locatable file (Req 9.4).
    lines = [f"final.mp4: {path.resolve()}"]

    if result.success:
        lines.append("Final validation: PASS")
        for name in _FINAL_CHECK_ORDER:
            lines.append(f"  [PASS] {name}")
        return "\n".join(lines)

    lines.append("Final validation: FAIL")
    # Derive which checks passed before the failure from the structured outcome
    # and the detail string, so the report mirrors exactly what was observed.
    detail = result.detail or ""
    for name in _FINAL_CHECK_ORDER:
        if name in detail:
            # This is the first failing check; name it and stop (Req 9.3).
            lines.append(f"  [FAIL] {name} - {detail}")
            break
        lines.append(f"  [PASS] {name}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Config loading, early cross-cutting ordering, and dry-run (Req 11.6, 11.7, 12.1)
# --------------------------------------------------------------------------- #
#
# Division of responsibility across tasks 14.2-14.4:
#   - Task 14.2 (THIS section) owns: load_config, the early-check ORDERING
#     (run_early_checks: config validation -> FFmpeg precondition -> research
#     connectivity self-test -> job work), run_dry_run, and routing dry-run from
#     main().
#   - Tasks 14.3/14.4 own the real pipeline BODIES of run_produce/run_research/
#     run_render/run_voice. Those bodies are expected to call run_early_checks()
#     up front (same ordering) and then do the job work; until they land the
#     run_* entry points remain NotImplementedError stubs.
#
# Cross-cutting ordering (design.md "Cross-cutting checks and their ordering"):
# within any FFmpeg-dependent command the early-check order is
#   1. config validation          (Req 11.2-11.4)
#   2. FFmpeg precondition (<=5 s) (Req 12.1 - before any other command processing)
#   3. research connectivity self-test (precedes any PAID research)
#   4. job work
# run_early_checks short-circuits on the FIRST failure so a later, more
# expensive check never runs after an earlier one has already failed.
#
# NO-PAID-CALL / NO-CODE-EXECUTION guarantee for dry-run (Req 11.6):
#   The connectivity self-test (``provider.connectivity_check()``) is a minimal
#   web-search probe and is the ONLY provider interaction performed in dry-run,
#   exactly as the design mandates ("run the FFmpeg precondition and research
#   connectivity self-test"). Dry-run performs NO paid research call, NO
#   animation-code generation, NO Manim render (no generated-code execution),
#   and NO TTS synthesis. To keep the unit suite free of any real network, the
#   provider is INJECTABLE via ``provider_factory`` (and ffmpeg via
#   ``ffmpeg_check``) so tests pass fakes and never construct a real OpenAI
#   client.

# The ordered pipeline stage names printed by dry-run (Req 11.6). This is the
# produce pipeline sequence from Req 7.4; research/render/voice are subsets, but
# dry-run always prints the full planned ordering so the operator sees the whole
# plan before committing to paid work.
_PLANNED_STAGES: tuple[str, ...] = (
    "research (web-grounded sources + script)",
    "generate animation code",
    "render silent video",
    "video approval gate",
    "voiceover (TTS)",
    "audio approval gate",
    "FFmpeg assembly",
    "final validation",
)


class _ConnectivityProvider(Protocol):
    """Minimal structural type for the research connectivity self-test seam.

    Only ``connectivity_check`` is needed for early checks and dry-run; the real
    :class:`vg.research.LLMProvider` satisfies this, and tests pass a fake with
    just this method so no OpenAI client is ever constructed.
    """

    def connectivity_check(self) -> ResearchConnectivity: ...


def _dry_run_requested() -> bool:
    """Best-effort read of the DRY_RUN flag straight from the environment.

    Used only when :func:`load_config` itself fails (so ``Config.dry_run`` is
    unavailable) to decide whether a configuration-load failure should be
    reported as a dry-run config failure (Req 11.7) rather than a hard error.
    Mirrors pydantic-settings' boolean parsing for the common truthy spellings.
    """
    raw = os.environ.get("DRY_RUN")
    if raw is None:
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on")


def load_config() -> Config:
    """Load :class:`Config` from the environment / ``.env`` (Req 11.1-11.4).

    Constructs ``Config()``, which reads every setting from environment
    variables (and a ``.env`` file). Pydantic enforces the field-level bounds at
    construction time (``api_timeout_s`` 1-600, ``retry_limit`` 0-10) and that
    required secrets/fields are present; a violation raises
    ``pydantic.ValidationError``.

    This helper translates that ``ValidationError`` into a :class:`ConfigError`
    whose message NAMES each offending field (Req 11.4, 11.7), so callers can
    report the failing values by name and exit non-zero without a traceback and
    without ever reaching a paid call. Stage-level required-value checks
    (``Config.validate_stage``) are applied separately by the early-check flow.
    """
    try:
        return Config()
    except ValidationError as exc:
        # Name every offending field (dotted location) so the operator can see
        # exactly which configuration values are missing/out-of-range (Req 11.4).
        names = ", ".join(".".join(str(p) for p in err["loc"]) for err in exc.errors())
        raise ConfigError(
            f"Invalid configuration; offending value(s): {names}"
        ) from exc


@dataclass
class EarlyCheckResult:
    """Outcome of the ordered early cross-cutting checks (Req 11.2-11.4, 12.1).

    ``ok`` is True only when all three early checks passed in order. On failure,
    ``failed_stage`` names which check failed ("config", "ffmpeg", or
    "connectivity") and ``detail`` carries a human-readable reason. ``connectivity``
    holds the self-test result when it ran (None if an earlier check stopped us).
    """

    ok: bool
    failed_stage: str | None          # "config" | "ffmpeg" | "connectivity" | None
    detail: str | None                # human-readable failure reason, or None
    connectivity: ResearchConnectivity | None   # self-test result if it ran


def _default_provider_factory(config: Config) -> _ConnectivityProvider:
    """Build the real research provider from ``config`` for the self-test.

    Imported lazily so merely importing ``vg.main`` (and the CLI argument tests)
    never pulls in the OpenAI SDK, and so the provider is only constructed when
    an early check actually needs it. Tests pass their own ``provider_factory``
    and never reach this.
    """
    from .research import OpenRouterLLMProvider

    return OpenRouterLLMProvider(config)


def run_early_checks(
    config: Config,
    *,
    stage: str = "research",
    provider_factory: Callable[[Config], _ConnectivityProvider] = _default_provider_factory,
    ffmpeg_check: Callable[[int], bool] = check_ffmpeg_available,
    ffmpeg_timeout_s: int = 5,
) -> EarlyCheckResult:
    """Run the ordered early cross-cutting checks for an FFmpeg-dependent command.

    Order (design.md "Cross-cutting checks and their ordering"):

    1. **Config validation** — ``config.validate_stage(stage)`` reports any
       missing/empty required values by name (Req 11.2, 11.3). Pydantic has
       already enforced numeric bounds at load time (Req 11.4).
    2. **FFmpeg precondition** — ``ffmpeg_check`` must confirm FFmpeg is on PATH
       within ``ffmpeg_timeout_s`` (<=5 s) BEFORE any other command processing
       (Req 12.1). A non-completing/absent toolchain stops here (Req 12.2, 12.3).
    3. **Research connectivity self-test** — ``provider.connectivity_check()``
       runs a minimal web-search probe; it must report web search available and
       >=1 citation (Req 1.9). This precedes any PAID research call.

    The checks SHORT-CIRCUIT on the first failure, so the FFmpeg check never runs
    when config is invalid and the (provider-touching) self-test never runs when
    FFmpeg is unavailable. ``provider_factory`` and ``ffmpeg_check`` are injected
    seams so tests drive the ordering with fakes/spies and make NO real calls.

    Returns an :class:`EarlyCheckResult`; it never raises for an expected check
    failure.
    """
    # --- 1. config validation (Req 11.2, 11.3) ---
    try:
        config.validate_stage(stage)
    except ConfigError as exc:
        return EarlyCheckResult(ok=False, failed_stage="config", detail=str(exc), connectivity=None)

    # --- 2. FFmpeg precondition, before any other command processing (Req 12.1) ---
    if not ffmpeg_check(ffmpeg_timeout_s):
        return EarlyCheckResult(
            ok=False,
            failed_stage="ffmpeg",
            detail=(
                "FFmpeg precondition failed: an FFmpeg executable must be "
                "resolvable on PATH (ffmpeg and ffprobe) and respond within "
                f"{ffmpeg_timeout_s} seconds."
            ),
            connectivity=None,
        )

    # --- 3. research connectivity self-test, before any PAID research (Req 1.9) ---
    provider = provider_factory(config)
    connectivity = provider.connectivity_check()
    if not connectivity.web_search_available or connectivity.citations_returned < 1:
        return EarlyCheckResult(
            ok=False,
            failed_stage="connectivity",
            detail=(
                "Research connectivity self-test failed: the configured model "
                f"did not return web citations ({connectivity.detail})."
            ),
            connectivity=connectivity,
        )

    return EarlyCheckResult(ok=True, failed_stage=None, detail=None, connectivity=connectivity)


def format_planned_stages() -> str:
    """Format the ordered planned pipeline stages for dry-run (Req 11.6)."""
    lines = ["Planned pipeline stages (dry-run; no paid calls, no code executed):"]
    for index, stage in enumerate(_PLANNED_STAGES, start=1):
        lines.append(f"  {index}. {stage}")
    return "\n".join(lines)


def run_dry_run(
    config: Config,
    *,
    stage: str = "research",
    provider_factory: Callable[[Config], _ConnectivityProvider] = _default_provider_factory,
    ffmpeg_check: Callable[[int], bool] = check_ffmpeg_available,
    out: TextIO | None = None,
) -> int:
    """Execute Dry_Run mode and return a process exit status (Req 11.6, 11.7).

    Dry_Run validates configuration, runs the FFmpeg precondition and the
    research connectivity self-test (in that order), prints the ORDERED planned
    pipeline stages, and exits — making NO paid API calls and executing NO
    generated code:

    - It performs NO paid research call, NO animation-code generation, NO Manim
      render, and NO TTS synthesis. The ONLY provider interaction is the
      connectivity self-test (a minimal web-search probe), per the design.
    - Config validation runs first via :func:`run_early_checks`. If it fails,
      dry-run reports the FAILING VALUES BY NAME and returns a NON-SUCCESS status
      (``2``), never reaching the FFmpeg check or the self-test (Req 11.7).
    - If config is valid but a later early check (FFmpeg precondition or the
      self-test) fails, dry-run reports that failure and returns non-success too,
      so the operator cannot mistake a broken environment for a green light.
    - On success it prints the ordered planned stages and returns ``0``.

    ``provider_factory`` and ``ffmpeg_check`` are injectable seams so tests run
    dry-run entirely with fakes and make NO real network/subprocess calls.
    """
    sink = out if out is not None else sys.stdout

    result = run_early_checks(
        config,
        stage=stage,
        provider_factory=provider_factory,
        ffmpeg_check=ffmpeg_check,
    )

    if not result.ok:
        if result.failed_stage == "config":
            # Req 11.7: config failure in dry-run -> report failing names, exit non-zero.
            sink.write(f"Dry-run: configuration invalid. {result.detail}\n")
        else:
            # FFmpeg precondition or connectivity self-test failed: report and
            # exit non-success so a broken environment is not mistaken for ready.
            sink.write(f"Dry-run: pre-flight check failed. {result.detail}\n")
        sink.flush()
        return 2

    # All early checks passed: print the ordered plan and exit success (Req 11.6).
    sink.write("Dry-run: configuration valid; FFmpeg available; research connectivity OK.\n")
    sink.write(format_planned_stages() + "\n")
    sink.write("Dry-run complete; no paid calls were made and no generated code was executed.\n")
    sink.flush()
    return 0


# --------------------------------------------------------------------------- #
# CLI: argparse command surface, argument validation, dispatch (Req 7.1-7.3)
# --------------------------------------------------------------------------- #
#
# This section is the orchestration-only command surface (Req 7.3): it builds
# the argparse parser, validates arguments, and dispatches to the run_* entry
# points. It holds NO research, animation-generation, or TTS logic.
#
# The run_* orchestration entry points share a uniform ``run_*(value, config)``
# signature so main()'s dispatch is uniform. Their bodies are owned by:
#   - run_produce  -> task 14.3 (full produce pipeline) -- IMPLEMENTED below
#   - run_research -> task 14.4 (research-only job)      -- stub
#   - run_render   -> task 14.4 (resume: generate + render) -- stub
#   - run_voice    -> task 14.4 (resume: voiceover)      -- stub
# Dry-run and the early cross-cutting ordering (config load -> FFmpeg
# precondition -> research self-test -> job work) are task 14.2. The 14.4 stubs
# raise NotImplementedError until implemented, so argument parsing/validation
# and the produce pipeline can be built and tested independently.

# The four subcommands the CLI exposes (Req 7.1). produce/research take a
# --topic; render/voice take a --job-id.
_TOPIC_COMMANDS = ("produce", "research")
_JOB_ID_COMMANDS = ("render", "voice", "assemble")


# A regenerate seam is anything producing a fresh artifact; the produce
# pipeline wires these to the real worker modules but tests inject fakes.
LLMProviderT = object       # structural: satisfies research/render provider seams
TTSProviderT = object       # structural: satisfies the voice provider seam

# Upper bound on video-gate REVISE/REGENERATE cycles in the produce pipeline.
# Each REGENERATE re-runs generate_animation_code + test_and_render and, if the
# regenerated video changed, re-runs the video gate (Req 7.9). This bound guards
# against an unbounded human-driven revise loop and, for tests, against a finite
# injected input sequence spinning forever; the SPEC behaviour is that a
# terminal APPROVE/REJECT/timeout always arrives first.
_MAX_VIDEO_REGEN_CYCLES = 10


def _accepts_param(fn: Callable[..., object], param_name: str) -> bool:
    """Return whether ``fn`` accepts a ``param_name`` keyword argument.

    Used to thread optional parameters (e.g. feedback, guidelines) into seams
    only when supported, without breaking fakes that do not define them.
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if param_name in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _accepts_feedback(fn: Callable[..., object]) -> bool:
    """Return whether ``fn`` accepts a ``feedback`` keyword argument (Req 7.8).

    Used to thread REVISE feedback into a code-generation seam only when it can
    receive it, so the real ``generate_animation_code`` (which regenerates from
    the research alone) and a feedback-aware fake are both supported without a
    broad ``TypeError`` catch that could mask real errors.
    """
    return _accepts_param(fn, "feedback")


def _default_llm_provider_factory(config: Config) -> LLMProviderT:
    """Build the real OpenRouter LLM provider (research + codegen/repair).

    Imported lazily so importing ``vg.main`` (and the CLI argument tests) never
    pulls in the OpenAI SDK. Tests pass their own ``llm_provider`` and never
    reach this.
    """
    from .research import OpenRouterLLMProvider

    return OpenRouterLLMProvider(config)


def _default_tts_provider_factory(config: Config) -> TTSProviderT:
    """Build the real OpenRouter TTS provider for voiceover synthesis.

    Imported lazily (see :func:`_default_llm_provider_factory`). Tests pass
    their own ``tts_provider`` and never reach this.
    """
    from .generate_voice import OpenRouterTTSProvider

    return OpenRouterTTSProvider(config)


def run_produce(
    topic: str,
    config: Config,
    *,
    guidelines: str | None = None,
    audio_first: bool = False,
    llm_provider: LLMProviderT | None = None,
    tts_provider: TTSProviderT | None = None,
    research_fn: Callable[..., object] | None = None,
    generate_animation_fn: Callable[..., Path] | None = None,
    render_fn: Callable[..., object] | None = None,
    voiceover_fn: Callable[..., Path] | None = None,
    synced_voiceover_fn: Callable[..., tuple[Path, list[float]]] | None = None,
    video_gate: Callable[..., VideoGateResult] | None = None,
    audio_gate: Callable[..., AudioGateResult] | None = None,
    assemble_fn: Callable[..., AssemblyResult] | None = None,
    validate_final_fn: Callable[..., FinalValidation] | None = None,
    early_checks_fn: Callable[..., EarlyCheckResult] | None = None,
    out: TextIO | None = None,
) -> int:
    """Run the full ``produce`` pipeline for ``topic`` in exact order (Req 7.4, 7.5, 7.8).

    This is ORCHESTRATION ONLY: it owns the sequence, the two human gates, and
    the stop/report/preserve policy, and delegates every unit of real work to a
    worker module. ``main.py`` contains no research, animation, or TTS logic;
    those live in ``research.py``/``render_video.py``/``generate_voice.py`` and
    are called through the seams below.

    The exact ordered sequence (Req 7.4) is:

    1. Early cross-cutting checks (config validation -> FFmpeg precondition ->
       research connectivity self-test). A failure stops BEFORE any
       Job_Directory is created and before any paid work beyond the self-test.
    2. Create the Job_Directory (``artifacts/<job_id>/``).
    3. Research the topic -> ``research.md`` / ``sources.json`` / ``script.json``.
    4. Generate + statically validate + render the silent video. A render
       failure STOPS, reports the failed phase/detail, preserves artifacts, and
       returns non-zero (Req 7.5) WITHOUT reaching the video gate.
    5. VIDEO GATE. ``APPROVED`` proceeds; ``REGENERATE`` records feedback,
       regenerates the animation + re-renders, and (Req 7.9) re-runs the gate
       only if the regenerated video changed; ``REJECTED``/``TIMED_OUT`` STOP,
       preserve artifacts, and return non-zero WITHOUT invoking the Voice_Module
       (Req 4.3).
    6. Generate + validate the voiceover. A ``VoiceoverError`` STOPS, reports,
       preserves artifacts, and returns non-zero.
    7. AUDIO GATE. ``APPROVED`` proceeds; ``NOT_OBTAINED`` STOPS, preserves the
       latest audio, and returns non-zero WITHOUT invoking assembly (Req 6.3, 6.7).
    8. FFmpeg assembly. A failure (duration mismatch or ffmpeg error) STOPS,
       reports, preserves inputs, and returns non-zero (Req 8).
    9. Final validation. A failure STOPS and reports the failing check (Req 9.3);
       on success the absolute ``final.mp4`` path and the per-check report are
       PRINTED and ``0`` is returned (Req 7.4, 7.7).

    Every external interaction is behind an injectable seam so the full pipeline
    is unit-testable with fakes and the no-real-client fixture is satisfied
    (Req 13.4, 13.5):

    - ``llm_provider`` / ``tts_provider``: the provider objects (constructed
      lazily from ``config`` by default so no OpenAI client is built unless the
      real pipeline runs).
    - ``research_fn`` / ``generate_animation_fn`` / ``render_fn`` /
      ``voiceover_fn`` / ``synced_voiceover_fn``: default to the worker-module functions.
    - ``video_gate`` / ``audio_gate``: default to the module gates.
    - ``assemble_fn`` / ``validate_final_fn``: default to :func:`assemble` /
      :func:`validate_final`.
    - ``early_checks_fn``: defaults to :func:`run_early_checks`.
    """
    sink = out if out is not None else sys.stdout

    # Resolve seams (lazy imports keep the OpenAI SDK out of plain `import vg.main`).
    if research_fn is None or generate_animation_fn is None or render_fn is None:
        from . import render_video as _render_mod
        from . import research as _research_mod
    if voiceover_fn is None or synced_voiceover_fn is None:
        from . import generate_voice as _voice_mod

    research_fn = research_fn if research_fn is not None else _research_mod.research_topic
    generate_animation_fn = (
        generate_animation_fn if generate_animation_fn is not None
        else _render_mod.generate_animation_code
    )
    render_fn = render_fn if render_fn is not None else _render_mod.test_and_render
    if voiceover_fn is None:
        voiceover_fn = _voice_mod.generate_voiceover
    if synced_voiceover_fn is None:
        synced_voiceover_fn = getattr(_voice_mod, "generate_synced_voiceover", None)
    video_gate = video_gate if video_gate is not None else video_approval_gate
    audio_gate = audio_gate if audio_gate is not None else audio_approval_gate
    assemble_fn = assemble_fn if assemble_fn is not None else assemble
    validate_final_fn = validate_final_fn if validate_final_fn is not None else validate_final
    early_checks_fn = early_checks_fn if early_checks_fn is not None else run_early_checks

    # --- Step 1: early cross-cutting checks BEFORE any Job_Directory / paid work.
    logger.info("stage pre-flight: running early checks (config, FFmpeg, and research API connectivity self-test)...")
    early = early_checks_fn(config, stage="research")
    if not early.ok:
        sink.write(
            f"produce: pre-flight check failed ({early.failed_stage}): {early.detail}\n"
        )
        sink.flush()
        return 2

    # Providers are only constructed once early checks pass, so a failed
    # pre-flight never builds a real OpenAI client.
    llm = llm_provider if llm_provider is not None else _default_llm_provider_factory(config)
    tts = tts_provider if tts_provider is not None else _default_tts_provider_factory(config)

    # --- Step 2: create the Job_Directory (artifacts/<job_id>/) (Req 7.4).
    job_id = mint_job_id(topic)
    job = resolve_job_paths(job_id, config.output_dir)
    job.root.mkdir(parents=True, exist_ok=True)
    sink.write(f"produce: created job {job_id} at {job.root.resolve()}\n")
    sink.flush()

    # Resolve per-job guidelines: explicit argument takes precedence; otherwise
    # auto-detect guidelines.txt inside this job's root (artifacts/<job-id>/guidelines.txt).
    from .render_video import resolve_guidelines
    effective_guidelines = resolve_guidelines(guidelines, base_dir=job.root)
    # If guidelines were supplied via CLI/argument, persist them to artifacts/<job-id>/guidelines.txt
    if effective_guidelines and guidelines is not None and not (job.root / "guidelines.txt").is_file():
        try:
            (job.root / "guidelines.txt").write_text(effective_guidelines, encoding="utf-8")
        except OSError:
            pass

    # Per-run token/cost accounting; a summary is logged at the end (and on
    # most early stops) so the operator sees per-stage + total tokens/cost.
    cost_tracker = CostTracker()

    # --- Step 3: research -> research.md / sources.json / script.json (Req 1).
    logger.info("stage research: starting web-grounded research for topic=%r", topic)
    try:
        research = research_fn(topic, job.root, llm, config)
    except Exception as exc:  # noqa: BLE001 - any research failure stops the pipeline
        _record_llm_usage(cost_tracker, "research", config.llm_model, llm)
        logger.error("stage research: failed: %s", exc)
        logger.info("%s", cost_tracker.summary())
        sink.write(
            f"produce: research failed; stopping. Existing artifacts preserved in "
            f"{job.root.resolve()}. Detail: {exc}\n"
        )
        sink.flush()
        return 1
    _record_llm_usage(cost_tracker, "research", config.llm_model, llm)
    logger.info(
        "stage research: done (%d source(s), %d scene(s))",
        len(getattr(research, "sources", []) or []),
        len(getattr(getattr(research, "script", None), "scenes", []) or []),
    )

    if audio_first:
        # --- Audio-First Pipeline: Step 4: Voiceover (per-scene sync) ---
        logger.info("stage voiceover: synthesizing narration via TTS per scene (audio-first sync)")
        try:
            if synced_voiceover_fn is not None:
                voice_res = synced_voiceover_fn(research.script, job.root, tts, config)
            elif voiceover_fn is not None and voiceover_fn is not _voice_mod.generate_voiceover:
                voice_res = voiceover_fn(research.script, job.root, tts, config)
            else:
                voice_res = _voice_mod.generate_synced_voiceover(research.script, job.root, tts, config)
        except Exception as exc:  # noqa: BLE001 - VoiceoverError (and any failure) stops
            logger.error("stage voiceover: failed: %s", exc)
            logger.info("%s", cost_tracker.summary())
            sink.write(
                f"produce: voiceover generation failed; stopping before the audio "
                f"gate. Existing artifacts preserved in {job.root.resolve()}. "
                f"Detail: {exc}\n"
            )
            sink.flush()
            return 1

        scene_durations: list[float] | None = None
        if isinstance(voice_res, tuple):
            voice_path, scene_durations = voice_res
        else:
            voice_path = voice_res

        cost_tracker.record(
            UsageRecord(
                stage="voiceover",
                model=config.tts_model,
                detail="audio synthesis: no token usage reported by the API",
            )
        )
        logger.info("stage voiceover: done (scene_durations=%s)", scene_durations)

        # --- Audio-First Pipeline: Step 5: AUDIO GATE ---
        def _regenerate_synced_voiceover() -> Path:
            nonlocal scene_durations
            if synced_voiceover_fn is not None:
                res = synced_voiceover_fn(research.script, job.root, tts, config)
            elif voiceover_fn is not None and voiceover_fn is not _voice_mod.generate_voiceover:
                res = voiceover_fn(research.script, job.root, tts, config)
            else:
                res = _voice_mod.generate_synced_voiceover(research.script, job.root, tts, config)
            if isinstance(res, tuple):
                scene_durations = res[1]
                return res[0]
            return res

        audio_result = audio_gate(job.voiceover_wav, _regenerate_synced_voiceover)
        if audio_result.decision != AudioGateDecision.APPROVED:
            preserved = audio_result.audio_path or job.voiceover_wav
            sink.write(
                f"produce: audio approval not obtained; stopping before video generation. "
                f"Latest audio preserved at {preserved.resolve()}."
                + (f" {audio_result.message}" if audio_result.message else "")
                + "\n"
            )
            sink.flush()
            return 1

        # --- Audio-First Pipeline: Step 6: generate + preview render animation (paced to audio) ---
        def _generate_and_render_af(feedback: str | None) -> object:
            logger.info("stage render: generating Manim animation code (paced to voiceover)%s",
                        " (incorporating revision feedback)" if feedback else "")
            codegen_kwargs: dict[str, Any] = {}
            if feedback is not None and _accepts_param(generate_animation_fn, "feedback"):
                codegen_kwargs["feedback"] = feedback
            current_guidelines = resolve_guidelines(None, base_dir=job.root) or effective_guidelines
            if current_guidelines is not None and _accepts_param(generate_animation_fn, "guidelines"):
                codegen_kwargs["guidelines"] = current_guidelines
            if scene_durations is not None and _accepts_param(generate_animation_fn, "scene_durations"):
                codegen_kwargs["scene_durations"] = scene_durations

            animation_path = generate_animation_fn(
                research, job.root, llm, config, **codegen_kwargs
            )
            _record_llm_usage(cost_tracker, "animation_codegen", config.effective_code_model, llm)
            logger.info(
                "stage render: rendering fast low-res PREVIEW for the approval gate "
                "(this can take a while; up to 300s per attempt, with repair retries)"
            )
            render_kwargs: dict[str, Any] = {}
            if _accepts_param(render_fn, "preview"):
                render_kwargs["preview"] = True
            if _accepts_param(render_fn, "provider"):
                render_kwargs["provider"] = llm
            if current_guidelines is not None and _accepts_param(render_fn, "guidelines"):
                render_kwargs["guidelines"] = current_guidelines
            if scene_durations is not None and _accepts_param(render_fn, "expected_duration_s"):
                render_kwargs["expected_duration_s"] = sum(scene_durations)

            result = render_fn(animation_path, job.root, config, **render_kwargs)
            logger.info(
                "stage render: preview attempt finished (success=%s, attempts=%s, phase=%s)",
                getattr(result, "success", None),
                getattr(result, "attempts", None),
                getattr(result, "failed_phase", None),
            )
            return result

        render_result = _generate_and_render_af(None)
        if not getattr(render_result, "success", False):
            phase = getattr(render_result, "failed_phase", None)
            detail = getattr(render_result, "error_detail", None)
            sink.write(
                f"produce: render failed (phase={phase}); stopping before the video "
                f"gate. Existing artifacts preserved in {job.root.resolve()}. "
                f"Detail: {detail}\n"
            )
            sink.flush()
            return 1

        # --- Audio-First Pipeline: Step 7: VIDEO GATE ---
        approved_video_hash = (
            hash_file(job.video_silent) if job.video_silent.is_file() else None
        )
        for _ in range(_MAX_VIDEO_REGEN_CYCLES + 1):
            gate = video_gate(job.video_silent)

            if gate.decision == VideoGateDecision.APPROVED:
                break

            if gate.decision in (VideoGateDecision.REJECTED, VideoGateDecision.TIMED_OUT):
                sink.write(
                    f"produce: video not approved ({gate.decision.value}); stopping "
                    f"before final render. Existing artifacts preserved in "
                    f"{job.root.resolve()}."
                    + (f" {gate.message}" if gate.message else "")
                    + "\n"
                )
                sink.flush()
                return 1

            if gate.decision == VideoGateDecision.REGENERATE:
                regen = _generate_and_render_af(gate.feedback)
                if not getattr(regen, "success", False):
                    phase = getattr(regen, "failed_phase", None)
                    detail = getattr(regen, "error_detail", None)
                    sink.write(
                        f"produce: re-render after revision failed (phase={phase}); "
                        f"stopping. Existing artifacts preserved in "
                        f"{job.root.resolve()}. Detail: {detail}\n"
                    )
                    sink.flush()
                    return 1
                changed, new_hash = content_changed(job.video_silent, approved_video_hash)
                approved_video_hash = new_hash
                if not changed:
                    break
                continue
        else:
            sink.write(
                "produce: video gate did not reach approval within the revision "
                f"limit; stopping. Existing artifacts preserved in {job.root.resolve()}.\n"
            )
            sink.flush()
            return 1

        # --- Audio-First Pipeline: Step 7b: FINAL full-quality render ---
        logger.info(
            "stage final-render: rendering approved animation at %dx%d@%g fps",
            int(config.render_width), int(config.render_height), float(config.render_fps),
        )
        final_render_kwargs: dict[str, Any] = {}
        if _accepts_param(render_fn, "preview"):
            final_render_kwargs["preview"] = False
        if _accepts_param(render_fn, "provider"):
            final_render_kwargs["provider"] = llm
        current_guidelines = resolve_guidelines(None, base_dir=job.root) or effective_guidelines
        if current_guidelines is not None and _accepts_param(render_fn, "guidelines"):
            final_render_kwargs["guidelines"] = current_guidelines
        if scene_durations is not None and _accepts_param(render_fn, "expected_duration_s"):
            final_render_kwargs["expected_duration_s"] = sum(scene_durations)

        final_render = render_fn(
            job.animation_py, job.root, config, **final_render_kwargs
        )
        logger.info(
            "stage final-render: finished (success=%s, attempts=%s, phase=%s)",
            getattr(final_render, "success", None),
            getattr(final_render, "attempts", None),
            getattr(final_render, "failed_phase", None),
        )
        if not getattr(final_render, "success", False):
            phase = getattr(final_render, "failed_phase", None)
            detail = getattr(final_render, "error_detail", None)
            logger.error("stage final-render: failed (phase=%s): %s", phase, detail)
            logger.info("%s", cost_tracker.summary())
            sink.write(
                f"produce: final full-quality render failed (phase={phase}); stopping "
                f"after video approval. Existing artifacts preserved in "
                f"{job.root.resolve()}. Detail: {detail}\n"
            )
            sink.flush()
            return 1
    else:
        # --- Step 4: generate + validate + render the silent video (Req 2, 3).
        #     A REGENERATE at the video gate re-enters here.
        def _generate_and_render(feedback: str | None) -> object:
            """Generate animation code (optionally with gate feedback) and render it.

            ``feedback`` is the REVISE feedback recorded at the video gate; it is
            threaded into the codegen call when supported so the regenerated
            animation incorporates the human's revision (Req 7.8). Returns the
            worker module's RenderResult.
            """
            logger.info("stage render: generating Manim animation code%s",
                        " (incorporating revision feedback)" if feedback else "")
            codegen_kwargs: dict[str, Any] = {}
            if feedback is not None and _accepts_param(generate_animation_fn, "feedback"):
                codegen_kwargs["feedback"] = feedback
            # Check if user updated artifacts/<job-id>/guidelines.txt during a revision gate
            current_guidelines = resolve_guidelines(None, base_dir=job.root) or effective_guidelines
            if current_guidelines is not None and _accepts_param(generate_animation_fn, "guidelines"):
                codegen_kwargs["guidelines"] = current_guidelines
            animation_path = generate_animation_fn(
                research, job.root, llm, config, **codegen_kwargs
            )
            _record_llm_usage(cost_tracker, "animation_codegen", config.effective_code_model, llm)
            logger.info(
                "stage render: rendering fast low-res PREVIEW for the approval gate "
                "(this can take a while; up to 300s per attempt, with repair retries)"
            )
            render_kwargs: dict[str, Any] = {}
            if _accepts_param(render_fn, "preview"):
                render_kwargs["preview"] = True
            if _accepts_param(render_fn, "provider"):
                render_kwargs["provider"] = llm
            if current_guidelines is not None and _accepts_param(render_fn, "guidelines"):
                render_kwargs["guidelines"] = current_guidelines
            result = render_fn(animation_path, job.root, config, **render_kwargs)
            logger.info(
                "stage render: preview attempt finished (success=%s, attempts=%s, phase=%s)",
                getattr(result, "success", None),
                getattr(result, "attempts", None),
                getattr(result, "failed_phase", None),
            )
            return result

        render_result = _generate_and_render(None)
        if not getattr(render_result, "success", False):
            phase = getattr(render_result, "failed_phase", None)
            detail = getattr(render_result, "error_detail", None)
            sink.write(
                f"produce: render failed (phase={phase}); stopping before the video "
                f"gate. Existing artifacts preserved in {job.root.resolve()}. "
                f"Detail: {detail}\n"
            )
            sink.flush()
            return 1

        # --- Step 5: VIDEO GATE (Req 4). Never invokes the Voice_Module while
        #     awaiting; REGENERATE loops back into generate+render and re-gates only
        #     if the regenerated video changed (Req 7.9). ---
        # Snapshot the just-rendered (and about-to-be-reviewed) video so a later
        # regeneration can be compared for a content change (Req 7.9).
        approved_video_hash = (
            hash_file(job.video_silent) if job.video_silent.is_file() else None
        )
        for _ in range(_MAX_VIDEO_REGEN_CYCLES + 1):
            gate = video_gate(job.video_silent)

            if gate.decision == VideoGateDecision.APPROVED:
                break

            if gate.decision in (VideoGateDecision.REJECTED, VideoGateDecision.TIMED_OUT):
                # Req 4.3/4.7/4.8: stop WITHOUT invoking the Voice_Module; preserve.
                sink.write(
                    f"produce: video not approved ({gate.decision.value}); stopping "
                    f"before voiceover. Existing artifacts preserved in "
                    f"{job.root.resolve()}."
                    + (f" {gate.message}" if gate.message else "")
                    + "\n"
                )
                sink.flush()
                return 1

            if gate.decision == VideoGateDecision.REGENERATE:
                # Req 7.8: record feedback and regenerate the affected artifact.
                regen = _generate_and_render(gate.feedback)
                if not getattr(regen, "success", False):
                    phase = getattr(regen, "failed_phase", None)
                    detail = getattr(regen, "error_detail", None)
                    sink.write(
                        f"produce: re-render after revision failed (phase={phase}); "
                        f"stopping. Existing artifacts preserved in "
                        f"{job.root.resolve()}. Detail: {detail}\n"
                    )
                    sink.flush()
                    return 1
                # Req 7.9: re-run the gate only if the regenerated video CHANGED.
                changed, new_hash = content_changed(job.video_silent, approved_video_hash)
                approved_video_hash = new_hash
                if not changed:
                    # Unchanged content needs no re-approval; the prior approval
                    # context does not apply here (we only reach REGENERATE on an
                    # explicit revise), so loop to re-gate on identical content is
                    # skipped and we proceed as approved.
                    break
                # Changed: loop and re-run the video gate on the new video.
                continue
        else:
            # Exhausted the regeneration safeguard without a terminal APPROVE.
            sink.write(
                "produce: video gate did not reach approval within the revision "
                f"limit; stopping. Existing artifacts preserved in {job.root.resolve()}.\n"
            )
            sink.flush()
            return 1

        # --- Step 5b: FINAL render (Req 3.3). The gate approved a fast low-res
        #     PREVIEW; now re-render the SAME approved animation.py at the configured
        #     1920x1080 @ 30fps so the video that gets voiced over and assembled is
        #     the full-quality output. The approved animation is unchanged, so no
        #     re-approval is needed (Req 7.9). ---
        logger.info(
            "stage final-render: rendering approved animation at %dx%d@%g fps",
            int(config.render_width), int(config.render_height), float(config.render_fps),
        )
        final_render_kwargs: dict[str, Any] = {}
        if _accepts_param(render_fn, "preview"):
            final_render_kwargs["preview"] = False
        if _accepts_param(render_fn, "provider"):
            final_render_kwargs["provider"] = llm
        current_guidelines = resolve_guidelines(None, base_dir=job.root) or effective_guidelines
        if current_guidelines is not None and _accepts_param(render_fn, "guidelines"):
            final_render_kwargs["guidelines"] = current_guidelines
        final_render = render_fn(
            job.animation_py, job.root, config, **final_render_kwargs
        )
        logger.info(
            "stage final-render: finished (success=%s, attempts=%s, phase=%s)",
            getattr(final_render, "success", None),
            getattr(final_render, "attempts", None),
            getattr(final_render, "failed_phase", None),
        )
        if not getattr(final_render, "success", False):
            phase = getattr(final_render, "failed_phase", None)
            detail = getattr(final_render, "error_detail", None)
            logger.error("stage final-render: failed (phase=%s): %s", phase, detail)
            logger.info("%s", cost_tracker.summary())
            sink.write(
                f"produce: final full-quality render failed (phase={phase}); stopping "
                f"after video approval. Existing artifacts preserved in "
                f"{job.root.resolve()}. Detail: {detail}\n"
            )
            sink.flush()
            return 1

        # --- Step 6: voiceover (Req 5). Only reached after an explicit video APPROVE.
        logger.info("stage voiceover: synthesizing narration via TTS (verbatim)")
        try:
            voiceover_fn(research.script, job.root, tts, config)
        except Exception as exc:  # noqa: BLE001 - VoiceoverError (and any failure) stops
            logger.error("stage voiceover: failed: %s", exc)
            logger.info("%s", cost_tracker.summary())
            sink.write(
                f"produce: voiceover generation failed; stopping before the audio "
                f"gate. Existing artifacts preserved in {job.root.resolve()}. "
                f"Detail: {exc}\n"
            )
            sink.flush()
            return 1
        # TTS (audio/speech) returns no token usage; record the stage for the report
        # so the cost summary lists every paid stage, with token/cost shown as n/a.
        cost_tracker.record(
            UsageRecord(
                stage="voiceover",
                model=config.tts_model,
                detail="audio synthesis: no token usage reported by the API",
            )
        )
        logger.info("stage voiceover: done")

        # --- Step 7: AUDIO GATE (Req 6). Never invokes assembly while awaiting;
        #     the regenerate seam re-synthesizes the voiceover (Req 6.5, 7.8). ---
        def _regenerate_voiceover() -> Path:
            """Re-synthesize the voiceover for the audio gate's regenerate seam."""
            return voiceover_fn(research.script, job.root, tts, config)

        audio_result = audio_gate(job.voiceover_wav, _regenerate_voiceover)
        if audio_result.decision != AudioGateDecision.APPROVED:
            # Req 6.3/6.7: approval not obtained -> do NOT invoke assembly; preserve
            # the most recently generated audio.
            preserved = audio_result.audio_path or job.voiceover_wav
            sink.write(
                f"produce: audio approval not obtained; stopping before assembly. "
                f"Latest audio preserved at {preserved.resolve()}."
                + (f" {audio_result.message}" if audio_result.message else "")
                + "\n"
            )
            sink.flush()
            return 1

    # --- Step 8: FFmpeg assembly (Req 8). Only reached after an audio APPROVE.
    logger.info("stage assembly: muxing silent video + narration into final.mp4")
    effective_speed = config.audio_speed
    effective_mode = config.sync_mode or "interactive"
    v_dur = probe_duration(job.video_silent)
    a_dur = probe_duration(job.voiceover_wav)
    if (
        config.interactive_assembly
        and effective_speed is None
        and effective_mode == "interactive"
        and v_dur is not None
        and a_dur is not None
        and abs(v_dur - a_dur) > 0.5
        and getattr(sys.stdin, "isatty", lambda: False)()
    ):
        prompt_speed, prompt_mode = prompt_assembly_sync(v_dur, a_dur, out=sink)
        effective_speed = prompt_speed
        effective_mode = prompt_mode
    elif effective_mode == "interactive":
        effective_mode = "exact"

    try:
        assembly = assemble_fn(
            job,
            config.sync_tolerance_s,
            audio_speed=effective_speed,
            sync_mode=effective_mode,
        )
    except TypeError:
        assembly = assemble_fn(job, config.sync_tolerance_s)
    if not assembly.success:
        logger.error("stage assembly: failed: %s", assembly.detail)
        logger.info("%s", cost_tracker.summary())
        sink.write(
            f"produce: assembly failed; stopping. Input files preserved in "
            f"{job.root.resolve()}. Detail: {assembly.detail}\n"
        )
        sink.flush()
        return 1
    logger.info("stage assembly: done")

    # --- Step 9: final validation (Req 9). On failure report the failing check;
    #     on success print the absolute path + per-check report (Req 7.4, 7.7). ---
    logger.info("stage validation: validating final.mp4 with ffprobe")
    final = validate_final_fn(job.final_mp4)
    if not final.success:
        logger.error("stage validation: failed: %s", final.detail)
        logger.info("%s", cost_tracker.summary())
        sink.write(
            f"produce: final validation failed; {final.detail}\n"
        )
        sink.flush()
        return 1
    logger.info("stage validation: done; final.mp4 is valid")

    # Success: log the per-stage + total token/cost report, then print the
    # absolute output path and the per-check validation report.
    logger.info("%s", cost_tracker.summary())
    sink.write(format_final_report(job.final_mp4, final) + "\n")
    sink.flush()
    return 0


# --------------------------------------------------------------------------- #
# Resume commands: research / render / voice (Req 10.5, 10.6, 7.1)
# --------------------------------------------------------------------------- #
#
# These three entry points share run_produce's orchestration-only contract:
# they own the stage SEQUENCE and the stop/report/preserve policy, and delegate
# every unit of real work to a worker module behind an injectable seam, so the
# unit suite drives them with fakes and makes NO paid/network/subprocess call.
#
# - run_research creates a NEW job and runs ONLY the research stage.
# - run_render RESUMES an existing job: it REUSES valid research artifacts
#   (research.md/sources.json/script.json) rather than regenerating them
#   (Req 10.5), then generates + renders the silent video. A missing/invalid
#   upstream artifact STOPS the run naming the specific artifact while
#   preserving everything that exists (Req 10.6).
# - run_voice RESUMES an existing job: it reuses the valid upstream artifacts
#   (script.json AND the rendered video_silent.mp4, per pipeline order) and runs
#   voiceover (Req 10.5); a missing/invalid upstream STOPS naming it (Req 10.6).
#
# The upstream artifact SETS are listed in pipeline order so check_upstream /
# require_upstream name the FIRST missing/invalid one (ResumeError), never
# touching any file on disk.
_RENDER_UPSTREAM = ("research_md", "sources_json", "script_json")
# Voice needs the research script AND the rendered silent video it narrates.
# They are listed in pipeline order so the earliest missing one is named first.
_VOICE_UPSTREAM = ("script_json", "video_silent")
# Assembly muxes the rendered silent video with the generated narration into
# final.mp4. Both media artifacts must already exist and be valid; listed in
# pipeline order so the earliest missing one (the video) is named first.
_ASSEMBLE_UPSTREAM = ("video_silent", "voiceover_wav")


def _load_script(job: JobPaths) -> Script:
    """Load the reused ``script.json`` artifact back into a :class:`Script`.

    The artifact was written by the research stage via ``Script.model_dump_json``
    (see ``research._write_artifacts``), so it round-trips through
    ``Script.model_validate_json``. ``check_upstream``/``require_upstream`` have
    already confirmed the artifact is valid before this is called, so parsing is
    expected to succeed; a parse failure here is surfaced to the caller as a
    stop condition rather than silently ignored.
    """
    return Script.model_validate_json(job.script_json.read_text(encoding="utf-8"))


def _load_sources(job: JobPaths) -> list[Source]:
    """Load the reused ``sources.json`` artifact back into a ``list[Source]``.

    ``sources.json`` was written as a JSON array of Source dumps (see
    ``research._write_artifacts``), so the shared ``list[Source]`` adapter
    (``_JSON_MODEL_ADAPTERS["sources_json"]``) parses it back. Upstream validity
    has already been confirmed by the resume check before this runs.
    """
    adapter = _JSON_MODEL_ADAPTERS["sources_json"]
    return adapter.validate_json(job.sources_json.read_text(encoding="utf-8"))


def _reconstruct_research_result(job: JobPaths) -> "ResearchResult":
    """Rebuild a :class:`ResearchResult` from the three on-disk research artifacts.

    ``generate_animation_code`` takes a whole :class:`ResearchResult`, but on
    resume the research stage has already run and its output lives on disk as
    three separate artifacts. This reconstructs the in-memory
    ``ResearchResult(research_md, sources, script)`` from them:

    - ``research_md`` <- the raw text of ``research.md`` (TEXT artifact);
    - ``sources``     <- ``sources.json`` parsed via the ``list[Source]`` adapter;
    - ``script``      <- ``script.json`` parsed via ``Script.model_validate_json``.

    The three artifacts were written together by the research stage from a
    single validated ``ResearchResult``, so reconstructing one from them
    re-validates the same cross-field invariant (every ``Scene.source_ids``
    resolves to a ``Source.id``) through the model validator. All three artifacts
    must already be confirmed valid by the resume check before this is called.
    """
    # Imported lazily and locally so plain `import vg.main` (and the CLI argument
    # tests) never pull in anything beyond what argument parsing needs; the model
    # is already imported at module top, but keeping the reconstruction here
    # documents that it is the render-resume path's concern.
    research_md = job.research_md.read_text(encoding="utf-8")
    sources = _load_sources(job)
    script = _load_script(job)
    return ResearchResult(research_md=research_md, sources=sources, script=script)


def run_research(
    topic: str,
    config: Config,
    *,
    llm_provider: LLMProviderT | None = None,
    research_fn: Callable[..., object] | None = None,
    early_checks_fn: Callable[..., EarlyCheckResult] | None = None,
    out: TextIO | None = None,
) -> int:
    """Create a new job and run ONLY the research stage for ``topic`` (Req 7.1).

    This is the research-only entry point: it does NOT generate animation,
    render, voice, assemble, or validate a final video. It:

    1. runs the ordered early cross-cutting checks (config validation -> FFmpeg
       precondition -> research connectivity self-test). A failure stops BEFORE
       any Job_Directory is created and before any paid work beyond the
       self-test, returning a non-success status;
    2. creates a NEW Job_Directory (``artifacts/<job_id>/``);
    3. runs the research stage via ``research_fn`` (``research_topic`` by
       default), which writes ``research.md`` / ``sources.json`` /
       ``script.json`` only after the whole result validates;
    4. prints the ``job_id`` and the research artifact locations and returns
       ``0``.

    On any research failure it stops, reports the error, preserves whatever
    artifacts exist, and returns non-zero. Seams (``llm_provider``,
    ``research_fn``, ``early_checks_fn``) are injectable so tests drive this with
    fakes and make NO real network call.
    """
    sink = out if out is not None else sys.stdout

    # Resolve seams; the worker import is lazy so plain `import vg.main` stays
    # free of the OpenAI SDK.
    if research_fn is None:
        from . import research as _research_mod
        research_fn = _research_mod.research_topic
    early_checks_fn = early_checks_fn if early_checks_fn is not None else run_early_checks

    # --- Step 1: early cross-cutting checks BEFORE any Job_Directory / paid work.
    early = early_checks_fn(config, stage="research")
    if not early.ok:
        sink.write(
            f"research: pre-flight check failed ({early.failed_stage}): {early.detail}\n"
        )
        sink.flush()
        return 2

    # The provider is only constructed once early checks pass, so a failed
    # pre-flight never builds a real OpenAI client.
    llm = llm_provider if llm_provider is not None else _default_llm_provider_factory(config)

    # --- Step 2: create the Job_Directory (artifacts/<job_id>/) (Req 10.1).
    job_id = mint_job_id(topic)
    job = resolve_job_paths(job_id, config.output_dir)
    job.root.mkdir(parents=True, exist_ok=True)
    sink.write(f"research: created job {job_id} at {job.root.resolve()}\n")
    sink.flush()

    # --- Step 3: research -> research.md / sources.json / script.json (Req 1).
    tracker = CostTracker()
    logger.info("stage research: starting web-grounded research for topic=%r", topic)
    try:
        research_fn(topic, job.root, llm, config)
    except Exception as exc:  # noqa: BLE001 - any research failure stops the command
        _record_llm_usage(tracker, "research", config.llm_model, llm)
        logger.error("stage research: failed: %s", exc)
        logger.info("%s", tracker.summary())
        sink.write(
            f"research: research failed; stopping. Existing artifacts preserved in "
            f"{job.root.resolve()}. Detail: {exc}\n"
        )
        sink.flush()
        return 1
    _record_llm_usage(tracker, "research", config.llm_model, llm)
    logger.info("stage research: done")
    logger.info("%s", tracker.summary())

    # --- Step 4: report the job id and the research artifact locations.
    sink.write(f"research: completed job {job_id}.\n")
    sink.write(f"  research.md:  {job.research_md.resolve()}\n")
    sink.write(f"  sources.json: {job.sources_json.resolve()}\n")
    sink.write(f"  script.json:  {job.script_json.resolve()}\n")
    sink.flush()
    return 0


def run_render(
    job_id: str,
    config: Config,
    *,
    guidelines: str | None = None,
    llm_provider: LLMProviderT | None = None,
    generate_animation_fn: Callable[..., Path] | None = None,
    render_fn: Callable[..., object] | None = None,
    early_checks_fn: Callable[..., EarlyCheckResult] | None = None,
    out: TextIO | None = None,
) -> int:
    """RESUME ``job_id`` and produce the silent video from reused research (Req 10.5, 10.6).

    Resumes an existing job rather than creating a new one: it REUSES the valid
    upstream research artifacts and does NOT regenerate research (Req 10.5), then
    generates animation code and renders the silent video. Sequence:

    1. run the ordered early cross-cutting checks; a failure stops with a
       non-success status before any job work;
    2. resolve the existing job's paths (``resolve_job_paths``);
    3. verify the required UPSTREAM research artifacts
       (``research.md``/``sources.json``/``script.json``) are valid via
       ``require_upstream``. If any is missing/invalid, STOP and report the
       SPECIFIC artifact (``ResumeError`` names it) while preserving every
       existing artifact (Req 10.6), returning non-zero. The research stage is
       NEVER re-run here (Req 10.5);
    4. reconstruct the :class:`ResearchResult` from the reused artifacts and run
       ``generate_animation_fn`` + ``render_fn`` to produce ``video_silent.mp4``
       (and ``render_report.json``);
    5. report render success/failure and return ``0``/non-zero.

    This resumes THROUGH the render stage only: the video gate and everything
    downstream are ``produce``'s job. Seams (``llm_provider``,
    ``generate_animation_fn``, ``render_fn``, ``early_checks_fn``) are injectable
    so tests drive this with fakes and make NO real network/subprocess call.
    """
    sink = out if out is not None else sys.stdout

    if generate_animation_fn is None or render_fn is None:
        from . import render_video as _render_mod
        generate_animation_fn = (
            generate_animation_fn if generate_animation_fn is not None
            else _render_mod.generate_animation_code
        )
        render_fn = render_fn if render_fn is not None else _render_mod.test_and_render
    early_checks_fn = early_checks_fn if early_checks_fn is not None else run_early_checks

    # --- Step 1: early cross-cutting checks before any job work.
    early = early_checks_fn(config, stage="research")
    if not early.ok:
        sink.write(
            f"render: pre-flight check failed ({early.failed_stage}): {early.detail}\n"
        )
        sink.flush()
        return 2

    # --- Step 2: resolve the EXISTING job's paths (no new Job_Directory).
    job = resolve_job_paths(job_id, config.output_dir)

    # Resolve per-job guidelines: explicit argument takes precedence; otherwise
    # auto-detect guidelines.txt inside this job's root (artifacts/<job-id>/guidelines.txt).
    from .render_video import resolve_guidelines
    effective_guidelines = resolve_guidelines(guidelines, base_dir=job.root)
    if effective_guidelines and guidelines is not None and not (job.root / "guidelines.txt").is_file():
        try:
            (job.root / "guidelines.txt").write_text(effective_guidelines, encoding="utf-8")
        except OSError:
            pass

    # --- Step 3: reuse valid upstream research; stop (naming it) on first bad
    #     one, preserving every existing artifact (Req 10.5, 10.6). ---
    try:
        reused = require_upstream(job, list(_RENDER_UPSTREAM))
    except ResumeError as exc:
        sink.write(
            f"render: cannot resume job {job_id}; required upstream artifact "
            f"{exc.field!r} ({exc.path}) is {exc.reason}. Existing artifacts are "
            f"preserved.\n"
        )
        sink.flush()
        return 1
    sink.write(
        f"render: resuming job {job_id}; reusing valid research artifacts: "
        f"{', '.join(reused)}.\n"
    )
    sink.flush()

    # The provider is only constructed after the upstream check passes.
    llm = llm_provider if llm_provider is not None else _default_llm_provider_factory(config)

    # --- Step 4: reconstruct the ResearchResult from the reused artifacts and
    #     generate + render the silent video (Req 2, 3). ---
    try:
        research = _reconstruct_research_result(job)
    except Exception as exc:  # noqa: BLE001 - a parse/validate failure stops the resume
        sink.write(
            f"render: could not load reused research artifacts for job {job_id}; "
            f"stopping. Existing artifacts preserved in {job.root.resolve()}. "
            f"Detail: {exc}\n"
        )
        sink.flush()
        return 1

    tracker = CostTracker()
    try:
        logger.info("stage render: generating Manim animation code")
        codegen_kwargs: dict[str, Any] = {}
        if effective_guidelines is not None and _accepts_param(generate_animation_fn, "guidelines"):
            codegen_kwargs["guidelines"] = effective_guidelines
        animation_path = generate_animation_fn(
            research, job.root, llm, config, **codegen_kwargs
        )
        _record_llm_usage(tracker, "animation_codegen", config.llm_model, llm)
        logger.info(
            "stage render: rendering silent video at %dx%d@%g fps "
            "(this can take a while; up to 300s per attempt, with repair retries)",
            int(config.render_width), int(config.render_height), float(config.render_fps),
        )
        render_kwargs: dict[str, Any] = {}
        if _accepts_param(render_fn, "provider"):
            render_kwargs["provider"] = llm
        if effective_guidelines is not None and _accepts_param(render_fn, "guidelines"):
            render_kwargs["guidelines"] = effective_guidelines
        render_result = render_fn(animation_path, job.root, config, **render_kwargs)
        logger.info(
            "stage render: attempt finished (success=%s, attempts=%s, phase=%s)",
            getattr(render_result, "success", None),
            getattr(render_result, "attempts", None),
            getattr(render_result, "failed_phase", None),
        )
    except Exception as exc:  # noqa: BLE001 - any generation/render failure stops
        logger.error("stage render: generate/render failed: %s", exc)
        logger.info("%s", tracker.summary())
        sink.write(
            f"render: generate/render failed; stopping. Existing artifacts "
            f"preserved in {job.root.resolve()}. Detail: {exc}\n"
        )
        sink.flush()
        return 1
    logger.info("%s", tracker.summary())

    if not getattr(render_result, "success", False):
        phase = getattr(render_result, "failed_phase", None)
        detail = getattr(render_result, "error_detail", None)
        sink.write(
            f"render: render failed (phase={phase}); stopping. Existing artifacts "
            f"preserved in {job.root.resolve()}. Detail: {detail}\n"
        )
        sink.flush()
        return 1

    # --- Step 5: report success.
    sink.write(
        f"render: completed job {job_id}; silent video at "
        f"{job.video_silent.resolve()}.\n"
    )
    sink.flush()
    return 0


def run_voice(
    job_id: str,
    config: Config,
    *,
    tts_provider: TTSProviderT | None = None,
    voiceover_fn: Callable[..., Path] | None = None,
    early_checks_fn: Callable[..., EarlyCheckResult] | None = None,
    out: TextIO | None = None,
) -> int:
    """RESUME ``job_id`` and generate the voiceover from reused upstream (Req 10.5, 10.6).

    Resumes an existing job through the voiceover stage. It REUSES the valid
    upstream artifacts rather than regenerating them (Req 10.5): for voice the
    upstream includes the research script (``script.json``) AND the rendered
    silent video (``video_silent.mp4``), per the pipeline order the voiceover
    narrates. Sequence:

    1. run the ordered early cross-cutting checks; a failure stops with a
       non-success status before any job work;
    2. resolve the existing job's paths (``resolve_job_paths``);
    3. verify the required UPSTREAM artifacts (``script.json`` then
       ``video_silent.mp4``, in pipeline order) are valid via
       ``require_upstream``. If any is missing/invalid, STOP and report the
       SPECIFIC artifact (``ResumeError`` names it) while preserving every
       existing artifact (Req 10.6), returning non-zero;
    4. load the reused :class:`Script` and run ``voiceover_fn`` (default
       ``generate_voiceover``) to produce ``voiceover.wav`` and
       ``voice_report.json``;
    5. report success/failure and return ``0``/non-zero.

    Seams (``tts_provider``, ``voiceover_fn``, ``early_checks_fn``) are
    injectable so tests drive this with fakes and make NO real network call.
    """
    sink = out if out is not None else sys.stdout

    if voiceover_fn is None:
        from . import generate_voice as _voice_mod
        voiceover_fn = _voice_mod.generate_voiceover
    early_checks_fn = early_checks_fn if early_checks_fn is not None else run_early_checks

    # --- Step 1: early cross-cutting checks before any job work.
    early = early_checks_fn(config, stage="tts")
    if not early.ok:
        sink.write(
            f"voice: pre-flight check failed ({early.failed_stage}): {early.detail}\n"
        )
        sink.flush()
        return 2

    # --- Step 2: resolve the EXISTING job's paths (no new Job_Directory).
    job = resolve_job_paths(job_id, config.output_dir)

    # --- Step 3: reuse valid upstream (script + silent video); stop naming the
    #     first bad one, preserving every existing artifact (Req 10.5, 10.6). ---
    try:
        reused = require_upstream(job, list(_VOICE_UPSTREAM))
    except ResumeError as exc:
        sink.write(
            f"voice: cannot resume job {job_id}; required upstream artifact "
            f"{exc.field!r} ({exc.path}) is {exc.reason}. Existing artifacts are "
            f"preserved.\n"
        )
        sink.flush()
        return 1
    sink.write(
        f"voice: resuming job {job_id}; reusing valid upstream artifacts: "
        f"{', '.join(reused)}.\n"
    )
    sink.flush()

    # The provider is only constructed after the upstream check passes.
    tts = tts_provider if tts_provider is not None else _default_tts_provider_factory(config)

    # --- Step 4: load the reused Script and generate the voiceover (Req 5). ---
    try:
        script = _load_script(job)
    except Exception as exc:  # noqa: BLE001 - a parse/validate failure stops the resume
        sink.write(
            f"voice: could not load reused script.json for job {job_id}; stopping. "
            f"Existing artifacts preserved in {job.root.resolve()}. Detail: {exc}\n"
        )
        sink.flush()
        return 1

    logger.info("stage voiceover: synthesizing narration via TTS (verbatim)")
    try:
        voiceover_fn(script, job.root, tts, config)
    except Exception as exc:  # noqa: BLE001 - VoiceoverError (and any failure) stops
        logger.error("stage voiceover: failed: %s", exc)
        sink.write(
            f"voice: voiceover generation failed; stopping. Existing artifacts "
            f"preserved in {job.root.resolve()}. Detail: {exc}\n"
        )
        sink.flush()
        return 1
    logger.info("stage voiceover: done")

    # --- Step 5: report success.
    sink.write(
        f"voice: completed job {job_id}; voiceover at "
        f"{job.voiceover_wav.resolve()}.\n"
    )
    sink.flush()
    return 0


def run_assemble(
    job_id: str,
    config: Config,
    *,
    ffmpeg_check: Callable[[int], bool] = check_ffmpeg_available,
    assemble_fn: Callable[..., AssemblyResult] | None = None,
    validate_final_fn: Callable[..., FinalValidation] | None = None,
    out: TextIO | None = None,
) -> int:
    """RESUME ``job_id`` and assemble ``final.mp4`` from the rendered media (Req 8, 9, 10.5, 10.6).

    Muxes the already-rendered silent video with the already-generated
    voiceover into ``final.mp4`` and validates it. Unlike ``produce`` there is
    NO human audio gate here: the inputs were already approved when they were
    produced, so this is a direct assemble-and-validate of existing artifacts.
    Sequence:

    1. config validation for the ``assembly`` stage (no provider credentials
       are required - assembly makes no paid call) and the FFmpeg precondition
       (``ffmpeg_check``); a failure stops before any job work (Req 12);
    2. resolve the existing job's paths (``resolve_job_paths``);
    3. verify the required UPSTREAM media (``video_silent.mp4`` then
       ``voiceover.wav``, in pipeline order) via ``require_upstream``; a
       missing/invalid one STOPS naming it, preserving every artifact (Req 10.6);
    4. ``assemble_fn`` muxes the two inputs within ``sync_tolerance_s`` (Req 8);
       a duration mismatch or FFmpeg failure stops and preserves the inputs;
    5. ``validate_final_fn`` validates ``final.mp4`` (Req 9); on success print
       the absolute path and the per-check report, else report the failing check.

    Seams (``ffmpeg_check``, ``assemble_fn``, ``validate_final_fn``) are
    injectable so tests drive this with fakes and make NO real subprocess call.
    """
    sink = out if out is not None else sys.stdout

    if assemble_fn is None:
        assemble_fn = assemble
    if validate_final_fn is None:
        validate_final_fn = validate_final

    # --- Step 1: config + FFmpeg precondition (no connectivity probe: assembly
    #     makes no network/paid call). ---
    try:
        config.validate_stage("assembly")
    except ConfigError as exc:
        sink.write(f"assemble: pre-flight check failed (config): {exc}\n")
        sink.flush()
        return 2
    if not ffmpeg_check(5):
        sink.write(
            "assemble: pre-flight check failed (ffmpeg): an FFmpeg executable "
            "must be resolvable on PATH (ffmpeg and ffprobe) and respond within "
            "5 seconds.\n"
        )
        sink.flush()
        return 2

    # --- Step 2: resolve the EXISTING job's paths (no new Job_Directory).
    job = resolve_job_paths(job_id, config.output_dir)

    # --- Step 3: reuse valid upstream media (silent video + voiceover); stop
    #     naming the first bad one, preserving every artifact (Req 10.5, 10.6). ---
    try:
        reused = require_upstream(job, list(_ASSEMBLE_UPSTREAM))
    except ResumeError as exc:
        sink.write(
            f"assemble: cannot resume job {job_id}; required upstream artifact "
            f"{exc.field!r} ({exc.path}) is {exc.reason}. Existing artifacts are "
            f"preserved.\n"
        )
        sink.flush()
        return 1
    sink.write(
        f"assemble: resuming job {job_id}; reusing valid media artifacts: "
        f"{', '.join(reused)}.\n"
    )
    sink.flush()

    # --- Step 4: FFmpeg assembly within the sync tolerance (Req 8). ---
    logger.info("stage assembly: muxing silent video + narration into final.mp4")
    effective_speed = config.audio_speed
    effective_mode = config.sync_mode or "interactive"
    v_dur = probe_duration(job.video_silent)
    a_dur = probe_duration(job.voiceover_wav)
    if (
        config.interactive_assembly
        and effective_speed is None
        and effective_mode == "interactive"
        and v_dur is not None
        and a_dur is not None
        and abs(v_dur - a_dur) > 0.5
        and getattr(sys.stdin, "isatty", lambda: False)()
    ):
        prompt_speed, prompt_mode = prompt_assembly_sync(v_dur, a_dur, out=sink)
        effective_speed = prompt_speed
        effective_mode = prompt_mode
    elif effective_mode == "interactive":
        effective_mode = "exact"

    try:
        assembly = assemble_fn(
            job,
            config.sync_tolerance_s,
            audio_speed=effective_speed,
            sync_mode=effective_mode,
        )
    except TypeError:
        assembly = assemble_fn(job, config.sync_tolerance_s)
    if not assembly.success:
        logger.error("stage assembly: failed: %s", assembly.detail)
        sink.write(
            f"assemble: assembly failed; stopping. Input files preserved in "
            f"{job.root.resolve()}. Detail: {assembly.detail}\n"
        )
        sink.flush()
        return 1
    logger.info("stage assembly: done")

    # --- Step 5: final validation (Req 9). ---
    logger.info("stage validation: validating final.mp4 with ffprobe")
    final = validate_final_fn(job.final_mp4)
    if not final.success:
        logger.error("stage validation: failed: %s", final.detail)
        sink.write(f"assemble: final validation failed; {final.detail}\n")
        sink.flush()
        return 1
    logger.info("stage validation: done; final.mp4 is valid")

    sink.write(format_final_report(job.final_mp4, final) + "\n")
    sink.flush()
    return 0


def run_thumbnail(
    args: argparse.Namespace,
    config: Config,
    *,
    provider: object | None = None,
    out: TextIO | None = None,
) -> int:
    """Generate a video thumbnail image for a job or a topic.

    1. Validate configuration for the ``thumbnail`` stage (ensures OPENROUTER_API_KEY
       and THUMBNAIL_MODEL are present and non-empty).
    2. Determine prompt and output destination:
       - If --job-id is provided, resolve job paths and use script.json metadata
         (or --prompt override). Output defaults to artifacts/<job-id>/thumbnail.png.
       - If --topic is provided (and no --job-id), synthesize a prompt from the topic
         (or --prompt override). Output defaults to artifacts/thumbnail-<slug>.png.
    3. Generate image using the ImageProvider and write to output file.
    4. Print resulting thumbnail path.
    """
    sink = out if out is not None else sys.stdout

    try:
        config.validate_stage("thumbnail")
    except ConfigError as exc:
        sink.write(f"thumbnail: pre-flight check failed (config): {exc}\n")
        sink.flush()
        return 2

    job_id = args.job_id.strip() if getattr(args, "job_id", None) else None
    topic = args.topic.strip() if getattr(args, "topic", None) else None
    custom_prompt = args.prompt.strip() if getattr(args, "prompt", None) else None
    custom_output = args.output.strip() if getattr(args, "output", None) else None

    from .generate_thumbnail import (
        OpenRouterImageProvider,
        build_thumbnail_prompt,
        generate_thumbnail,
    )

    if job_id:
        job = resolve_job_paths(job_id, config.output_dir)
        output_path = Path(custom_output) if custom_output else (job.thumbnail_png or (job.root / "thumbnail.png"))
        if custom_prompt:
            prompt = custom_prompt
        elif job.script_json.is_file():
            try:
                script = Script.model_validate_json(job.script_json.read_text(encoding="utf-8"))
                scene = script.scenes[0]
                prompt = build_thumbnail_prompt(
                    title=scene.title,
                    visual_description=scene.visual_description,
                    narration=scene.narration,
                )
            except Exception as exc:
                logger.warning("Could not parse script.json: %s; falling back to job id", exc)
                prompt = build_thumbnail_prompt(title=job_id)
        else:
            prompt = build_thumbnail_prompt(title=job_id)
    elif topic:
        output_path = Path(custom_output) if custom_output else (config.output_dir / f"thumbnail-{_slugify(topic)}.png")
        prompt = custom_prompt if custom_prompt else build_thumbnail_prompt(title=topic)
    else:
        sink.write("thumbnail: either --job-id or --topic is required.\n")
        sink.flush()
        return 2

    if provider is None:
        provider = OpenRouterImageProvider(config)

    logger.info("stage thumbnail: generating thumbnail with model %s", config.thumbnail_model)
    sink.write(f"thumbnail: generating thumbnail image with model {config.thumbnail_model}...\n")
    sink.flush()

    try:
        generate_thumbnail(
            output_path=output_path,
            prompt=prompt,
            model=config.thumbnail_model,
            provider=provider,  # type: ignore[arg-type]
            timeout_s=config.api_timeout_s,
        )
    except Exception as exc:
        logger.error("stage thumbnail: failed: %s", exc)
        sink.write(f"thumbnail: generation failed: {exc}\n")
        sink.flush()
        return 1

    logger.info("stage thumbnail: done; saved to %s", output_path)
    sink.write(f"thumbnail: successfully saved to {output_path.resolve()}\n")
    sink.flush()
    return 0


def run_description(
    args: argparse.Namespace,
    config: Config,
    *,
    provider: object | None = None,
    out: TextIO | None = None,
) -> int:
    """Generate a structured YouTube description in Markdown for a job or a topic.

    1. Validate configuration for the ``description`` stage (ensures OPENROUTER_API_KEY
       is set and non-empty).
    2. Determine prompt and output destination:
       - If --job-id is provided, resolve job paths, read script.json, sources.json,
         and research.md to synthesize a rich YouTube description prompt.
         Output defaults to artifacts/<job-id>/description.md.
       - If --topic is provided (and no --job-id), synthesize a prompt from the topic.
         Output defaults to artifacts/description-<slug>.md.
    3. Generate description using DescriptionProvider and write to output file.
    4. Print resulting description path.
    """
    sink = out if out is not None else sys.stdout

    try:
        config.validate_stage("description")
    except ConfigError as exc:
        sink.write(f"description: pre-flight check failed (config): {exc}\n")
        sink.flush()
        return 2

    job_id = args.job_id.strip() if getattr(args, "job_id", None) else None
    topic = args.topic.strip() if getattr(args, "topic", None) else None
    custom_output = args.output.strip() if getattr(args, "output", None) else None

    from .generate_description import (
        OpenRouterDescriptionProvider,
        build_description_prompt,
        generate_description_file,
    )

    if job_id:
        job = resolve_job_paths(job_id, config.output_dir)
        output_path = Path(custom_output) if custom_output else (job.description_md or (job.root / "description.md"))

        script: Script | None = None
        sources: list[Source] | None = None
        research_md: str | None = None

        if job.script_json.is_file():
            try:
                script = Script.model_validate_json(job.script_json.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Could not parse script.json: %s", exc)

        if job.sources_json.is_file():
            try:
                sources_data = json.loads(job.sources_json.read_text(encoding="utf-8"))
                sources = [Source.model_validate(s) for s in sources_data]
            except Exception as exc:
                logger.warning("Could not parse sources.json: %s", exc)

        if job.research_md.is_file():
            try:
                research_md = job.research_md.read_text(encoding="utf-8")
            except Exception as exc:
                logger.warning("Could not read research.md: %s", exc)

        prompt = build_description_prompt(
            script=script,
            sources=sources,
            research_md=research_md,
            topic=job_id,
        )
    elif topic:
        output_path = Path(custom_output) if custom_output else (config.output_dir / f"description-{_slugify(topic)}.md")
        prompt = build_description_prompt(topic=topic)
    else:
        sink.write("description: either --job-id or --topic is required.\n")
        sink.flush()
        return 2

    model = config.effective_content_model
    if not model:
        sink.write("description: no content model configured (set CONTENT_MODEL or LLM_MODEL in .env).\n")
        sink.flush()
        return 2

    if provider is None:
        provider = OpenRouterDescriptionProvider(config)

    logger.info("stage description: generating YouTube description with model %s", model)
    sink.write(f"description: generating YouTube description with model {model}...\n")
    sink.flush()

    try:
        generate_description_file(
            output_path=output_path,
            prompt=prompt,
            model=model,
            provider=provider,  # type: ignore[arg-type]
            timeout_s=config.api_timeout_s,
        )
    except Exception as exc:
        logger.error("stage description: failed: %s", exc)
        sink.write(f"description: generation failed: {exc}\n")
        sink.flush()
        return 1

    logger.info("stage description: done; saved to %s", output_path)
    sink.write(f"description: successfully saved to {output_path.resolve()}\n")
    sink.flush()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ``vg`` argparse parser with its subcommands (Req 7.1).

    Exposes ``produce --topic``, ``research --topic``, ``render --job-id``,
    ``voice --job-id``, and ``assemble --job-id``. ``--topic``/``--job-id`` are declared
    ``required=True`` so argparse itself rejects a MISSING argument (exiting
    with status 2 via ``parser.error``); the additional emptiness/whitespace
    check that also rejects empty and whitespace-only values lives in
    :func:`main`, so both missing and empty arguments are refused BEFORE any
    job work or Job_Directory creation (Req 7.2). An unknown command is rejected
    by argparse (``required=True`` on the subparsers).
    """
    parser = argparse.ArgumentParser(
        prog="vg",
        description="Produce narrated technical explainer videos from a topic.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    produce = subparsers.add_parser("produce", help="run the full topic -> MP4 pipeline")
    produce.add_argument("--topic", required=True, help="the topic to produce a video for")
    produce.add_argument(
        "--guidelines",
        default=None,
        help="custom prompt guidelines or path to a guidelines text file for animation code generation",
    )
    produce.add_argument(
        "--audio-speed",
        type=float,
        default=None,
        help="manual voiceover speed multiplier (0.5 to 2.0, e.g. 0.8 to slow down audio)",
    )
    produce.add_argument(
        "--sync-mode",
        choices=["interactive", "stretch", "pad", "exact"],
        default=None,
        help="assembly sync mode: interactive, stretch (auto-match video duration), pad (silence), or exact",
    )
    produce.add_argument(
        "--no-interactive",
        dest="interactive",
        action="store_false",
        default=True,
        help="disable interactive prompts during assembly",
    )
    produce.add_argument(
        "--audio-first",
        dest="audio_first",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="generate voiceover first and pace scene animations to match exact voiceover durations (default: True)",
    )

    research = subparsers.add_parser("research", help="create a job and research a topic")
    research.add_argument("--topic", required=True, help="the topic to research")

    render = subparsers.add_parser("render", help="resume a job: generate + render the silent video")
    render.add_argument("--job-id", dest="job_id", required=True, help="the Job_Id to resume")
    render.add_argument(
        "--guidelines",
        default=None,
        help="custom prompt guidelines or path to a guidelines text file for animation code generation",
    )

    voice = subparsers.add_parser("voice", help="resume a job: generate the voiceover")
    voice.add_argument("--job-id", dest="job_id", required=True, help="the Job_Id to resume")

    assemble_cmd = subparsers.add_parser(
        "assemble", help="resume a job: mux the silent video + voiceover into final.mp4"
    )
    assemble_cmd.add_argument("--job-id", dest="job_id", required=True, help="the Job_Id to assemble")
    assemble_cmd.add_argument(
        "--audio-speed",
        type=float,
        default=None,
        help="manual voiceover speed multiplier (0.5 to 2.0, e.g. 0.8 to slow down audio)",
    )
    assemble_cmd.add_argument(
        "--sync-mode",
        choices=["interactive", "stretch", "pad", "exact"],
        default=None,
        help="assembly sync mode: interactive, stretch (auto-match video duration), pad (silence), or exact",
    )
    assemble_cmd.add_argument(
        "--no-interactive",
        dest="interactive",
        action="store_false",
        default=True,
        help="disable interactive prompts during assembly",
    )

    thumbnail_cmd = subparsers.add_parser(
        "thumbnail", help="generate a YouTube/video thumbnail image for a job or topic"
    )
    thumbnail_cmd.add_argument("--job-id", dest="job_id", default=None, help="the Job_Id to generate a thumbnail for")
    thumbnail_cmd.add_argument("--topic", default=None, help="the topic to generate a thumbnail for (if no job-id is provided)")
    thumbnail_cmd.add_argument("--prompt", default=None, help="override the prompt sent to the image model")
    thumbnail_cmd.add_argument("--output", default=None, help="custom output image file path (defaults to artifacts/<job-id>/thumbnail.png)")

    desc_cmd = subparsers.add_parser(
        "description", help="generate a structured YouTube description in Markdown for a job or topic"
    )
    desc_cmd.add_argument("--job-id", dest="job_id", default=None, help="the Job_Id to generate description for")
    desc_cmd.add_argument("--topic", default=None, help="the topic to generate description for (if no job-id is provided)")
    desc_cmd.add_argument("--output", default=None, help="custom output markdown file path (defaults to artifacts/<job-id>/description.md)")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Console entry point for the ``vg`` command (Req 7.1, 7.2, 7.3).

    Parses ``argv`` (defaulting to ``sys.argv[1:]``), validates the required
    argument, and dispatches to the matching ``run_*`` orchestration entry
    point. This function is orchestration-only (Req 7.3): it contains no
    research, animation-generation, or TTS logic.

    Argument validation (Req 7.2) happens BEFORE any job work:

    - A MISSING ``--topic``/``--job-id`` (or an unknown command) is rejected by
      argparse, which calls ``parser.error`` and raises ``SystemExit(2)``.
    - An EMPTY or whitespace-only ``--topic``/``--job-id`` is rejected here via
      ``parser.error`` (also ``SystemExit(2)``), reporting the offending
      argument by name.

    In both cases the ``run_*`` entry points are never reached, so NO
    Job_Directory is created for a rejected command. Only after validation
    passes does ``main`` dispatch to the matching ``run_*``.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    # Reject empty / whitespace-only required arguments BEFORE any job work so no
    # Job_Directory is created for a bad command (Req 7.2). argparse already
    # handled the MISSING case via required=True; this covers empty strings.
    if args.command in _TOPIC_COMMANDS:
        if args.topic is None or not args.topic.strip():
            parser.error("argument --topic is required and must not be empty")
    elif args.command in _JOB_ID_COMMANDS:
        if args.job_id is None or not args.job_id.strip():
            parser.error("argument --job-id is required and must not be empty")
    elif args.command in ("thumbnail", "description"):
        has_job_id = bool(args.job_id and args.job_id.strip())
        has_topic = bool(args.topic and args.topic.strip())
        if not has_job_id and not has_topic:
            parser.error("argument --job-id or --topic is required and must not be empty")

    # Load configuration up front (Req 11.1-11.4). When Dry_Run mode is selected
    # (DRY_RUN=true), the produce/research path runs the dry-run flow instead of
    # the real pipeline: it validates config, runs the FFmpeg precondition and
    # research connectivity self-test, prints the ordered planned stages, and
    # exits WITHOUT any paid call or generated-code execution (Req 11.6, 11.7).
    #
    # Config is only loaded here, AFTER argument validation, so a bad --topic/
    # --job-id is still rejected first (Req 7.2) and no Job_Directory is created.
    # A configuration that fails to even load (missing required / out-of-range)
    # surfaces as a ConfigError; in dry-run that is reported by name with a
    # non-success exit (Req 11.7), otherwise it is re-raised for the real
    # pipeline (task 14.3/14.4) to handle.
    try:
        config = load_config()
    except ConfigError as exc:
        # Only produce/research consult config this early (they drive paid work);
        # in dry-run a load failure must report the failing names and exit
        # non-zero (Req 11.7). The DRY_RUN flag itself may be unreadable if the
        # whole config failed to construct, so we detect dry-run from the raw
        # environment as a fallback for this edge.
        if args.command in _TOPIC_COMMANDS and _dry_run_requested():
            sys.stdout.write(f"Dry-run: configuration invalid. {exc}\n")
            sys.stdout.flush()
            return 2
        # Non-dry-run (or render/voice): surface the configuration error.
        parser.error(str(exc))

    # Apply command-line overrides for assembly controls:
    if getattr(args, "audio_speed", None) is not None:
        config.audio_speed = args.audio_speed
    if getattr(args, "sync_mode", None) is not None:
        config.sync_mode = args.sync_mode
    if not getattr(args, "interactive", True):
        config.interactive_assembly = False

    # Configure logging per LOG_LEVEL now that config is loaded, so every stage
    # emits progress/usage lines at the requested verbosity with secrets
    # redacted (Req 11.5). Done before dispatch so dry-run and all run_* share it.
    configure_logging(config)

    # Route dry-run for the paid-research commands before any job work.
    if args.command in _TOPIC_COMMANDS and config.dry_run:
        return run_dry_run(config)

    # Dispatch to the matching orchestration entry point, passing the loaded
    # config. run_produce (14.3) is implemented; run_research/run_render/
    # run_voice (14.4) remain stubs but share the (value, config) signature so
    # the dispatch is uniform.
    if args.command == "produce":
        guidelines_val = getattr(args, "guidelines", None)
        kwargs: dict[str, Any] = {}
        if _accepts_param(run_produce, "guidelines"):
            kwargs["guidelines"] = guidelines_val
        if _accepts_param(run_produce, "audio_first"):
            kwargs["audio_first"] = getattr(args, "audio_first", True)
        return run_produce(args.topic, config, **kwargs)
    if args.command == "research":
        return run_research(args.topic, config)
    if args.command == "render":
        guidelines_val = getattr(args, "guidelines", None)
        kwargs = {"guidelines": guidelines_val} if _accepts_param(run_render, "guidelines") else {}
        return run_render(args.job_id, config, **kwargs)
    if args.command == "voice":
        return run_voice(args.job_id, config)
    if args.command == "assemble":
        return run_assemble(args.job_id, config)
    if args.command == "thumbnail":
        return run_thumbnail(args, config)
    if args.command == "description":
        return run_description(args, config)

    # Unreachable: argparse requires a known subcommand. Defensive fallback.
    parser.error(f"unknown command: {args.command!r}")
    return 2


# --------------------------------------------------------------------------- #
# Re-approval-on-change detection (Req 7.9)
# --------------------------------------------------------------------------- #
#
# Req 7.9: if a regenerated artifact changes content that was previously
# approved, the CLI must request approval again for the affected content before
# proceeding; if the regenerated content is UNCHANGED from the previously
# approved version, re-approval is skipped.
#
# These helpers are pure (apart from reading a file to hash it) and
# orchestration-level: they only DECIDE whether re-approval is required. They
# never prompt, never regenerate, and never invoke a gate. The orchestrator uses
# them around a REVISE/REGENERATE cycle like so:
#
#   1. At the moment the user APPROVES an artifact, snapshot its content hash:
#          approved_hash = hash_bytes(path.read_bytes())   # or hash_file(path)
#   2. The user later triggers a REVISE/REGENERATE at the same gate; the
#      orchestrator regenerates the artifact in place.
#   3. After regeneration, re-check against the snapshot:
#          changed, new_hash = content_changed(path, approved_hash)
#      - If ``changed`` is True, the regenerated content differs from the
#        previously approved version, so the orchestrator RE-RUNS the approval
#        gate for the affected artifact before proceeding (Req 7.9).
#      - If ``changed`` is False, the content is byte-for-byte identical to the
#        last-approved version, so re-approval is SKIPPED and the orchestrator
#        proceeds. The orchestrator also updates its snapshot to ``new_hash``
#        after each (re-)approval so the next cycle compares against the latest
#        approved content.
#
# A content-hash comparison (sha256 of the raw bytes) is used so large media
# artifacts (e.g. video_silent.mp4, voiceover.wav) compare cheaply by digest
# rather than by holding two full copies in memory.

# Hashing algorithm used for all approved-content snapshots. sha256 is cheap
# relative to media generation and collision risk is negligible for this use.
_REAPPROVAL_HASH_ALGO = "sha256"


def hash_bytes(content: bytes | str) -> str:
    """Return the hex ``sha256`` digest of ``content`` (Req 7.9).

    ``str`` input is encoded as UTF-8 before hashing so text and byte artifacts
    hash consistently. The digest is the stable snapshot the orchestrator stores
    at approval time and compares against after regeneration.
    """
    data = content.encode("utf-8") if isinstance(content, str) else content
    return hashlib.new(_REAPPROVAL_HASH_ALGO, data).hexdigest()


def hash_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """Return the hex ``sha256`` digest of the file at ``path`` (Req 7.9).

    Reads the file in bounded chunks (default 1 MiB) so large media artifacts
    are digested without loading the whole file into memory. This is the
    path-based counterpart to :func:`hash_bytes` and the way the orchestrator
    snapshots an approved artifact's content hash at approval time.
    """
    digest = hashlib.new(_REAPPROVAL_HASH_ALGO)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def requires_reapproval(
    previous_content: bytes | str | None,
    new_content: bytes | str,
) -> bool:
    """Return whether a regenerated artifact needs re-approval (Req 7.9).

    Decides, in memory, whether ``new_content`` must be re-approved after a
    regeneration by comparing it against the previously approved content.

    Contract:

    - Returns ``True`` iff ``new_content`` DIFFERS from ``previous_content``
      (compared byte-for-byte via their sha256 digests); i.e. the regeneration
      changed content that was previously approved, so approval is requested
      again before proceeding (Req 7.9).
    - Returns ``False`` when the two are byte-for-byte IDENTICAL: the regenerated
      content matches the last-approved version, so re-approval is skipped
      (Req 7.9). ``str`` and ``bytes`` are compared by their UTF-8 bytes, so a
      ``str`` and the equivalent ``bytes`` are treated as identical.
    - ``previous_content is None`` means there is NO previously approved snapshot
      to compare against. There is nothing whose approval could be invalidated by
      a change, yet the new content has never been approved either, so this
      conservatively returns ``True`` (approval is required). In the normal
      pipeline the orchestrator only calls this after a prior approval exists, so
      this branch is the safe default rather than the common path.

    This helper is specifically about RE-approval after regeneration; the
    first-time approval of freshly generated content is the ordinary gate
    (Req 4, Req 6), not this function.
    """
    if previous_content is None:
        # No prior approved snapshot: nothing to compare, so conservatively
        # require approval rather than silently proceeding on unapproved content.
        return True
    return hash_bytes(previous_content) != hash_bytes(new_content)


def content_changed(path: Path, previous_hash: str | None) -> tuple[bool, str]:
    """Detect whether the artifact at ``path`` changed since ``previous_hash`` (Req 7.9).

    The path-based counterpart to :func:`requires_reapproval`, used by the
    orchestrator to snapshot approved content and detect changes after a
    REVISE/REGENERATE cycle without holding two full copies of a large media
    file in memory.

    ``previous_hash`` is the digest snapshotted at approval time (from
    :func:`hash_file`); pass ``None`` when no approved snapshot exists yet.

    Returns a ``(changed, new_hash)`` tuple:

    - ``new_hash`` is the current sha256 digest of the file at ``path``; the
      orchestrator stores it as the new snapshot after each (re-)approval so the
      next cycle compares against the latest approved content.
    - ``changed`` is ``True`` iff the file's current digest differs from
      ``previous_hash`` (the regenerated artifact changed previously approved
      content -> re-approval required, Req 7.9), and ``False`` when the digests
      match (unchanged -> re-approval skipped). When ``previous_hash is None``
      there is no approved snapshot to compare against, so ``changed`` is ``True``
      (consistent with :func:`requires_reapproval`).
    """
    new_hash = hash_file(path)
    if previous_hash is None:
        return True, new_hash
    return (new_hash != previous_hash), new_hash


if __name__ == "__main__":
    sys.exit(main())
