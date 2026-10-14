"""Unit tests for the video approval gate flow (`video_approval_gate`).

Validates: Requirements 4.1, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9

The video gate displays the absolute video path and requests an
Approval_Decision, then returns a terminal `VideoGateResult`:

- APPROVE                         -> APPROVED  (orchestrator proceeds to voiceover, Req 4.4)
- REVISE + 1-2000 char feedback   -> REGENERATE with that feedback (Req 4.6)
- REVISE without usable feedback  -> re-prompt WITHOUT regenerating (Req 4.5)
- REJECT                          -> REJECTED  (stop, artifacts preserved, Req 4.7)
- timeout (300 s)                 -> TIMED_OUT (not approved, Req 4.8)
- invalid                         -> re-request the decision (Req 4.9)

The gate NEVER invokes the Voice_Module while awaiting a decision (Req 4.3).
These tests drive the gate with injected input sequences (no real stdin).
"""
import io
from pathlib import Path

import pytest

from vg.main import VIDEO_GATE_TIMEOUT_S, video_approval_gate
from vg.models import GateOutcome, VideoGateDecision, VideoGateResult


class _ScriptedPrompt:
    """A fake `prompt_fn` that returns a queued sequence of GateOutcomes.

    Each call pops the next decision from the sequence, mirroring the real
    `prompt_gate` signature `(prompt, timeout_s, *, stream=..., reader=...)`.
    Records the prompts it was shown so tests can assert the absolute path and
    that it was asked again on re-request/re-prompt.
    """

    def __init__(self, decisions: list[GateOutcome]) -> None:
        self._decisions = list(decisions)
        self.prompts: list[str] = []
        self.timeouts: list[int] = []

    def __call__(self, prompt: str, timeout_s: int, *, stream=None, reader=None) -> GateOutcome:
        self.prompts.append(prompt)
        self.timeouts.append(timeout_s)
        if not self._decisions:
            raise AssertionError("prompt_fn called more times than decisions provided")
        return self._decisions.pop(0)


class _ScriptedFeedback:
    """A fake feedback reader returning a queued sequence of raw lines."""

    def __init__(self, lines: list[str | None]) -> None:
        self._lines = list(lines)
        self.calls = 0

    def __call__(self, stream, timeout_s) -> str | None:
        self.calls += 1
        if not self._lines:
            raise AssertionError("feedback_reader called more times than lines provided")
        return self._lines.pop(0)


def _approve() -> GateOutcome:
    return GateOutcome(decision="APPROVE", feedback=None)


def _revise() -> GateOutcome:
    return GateOutcome(decision="REVISE", feedback=None)


def _reject() -> GateOutcome:
    return GateOutcome(decision="REJECT", feedback=None)


def _invalid() -> GateOutcome:
    return GateOutcome(decision="INVALID", feedback=None)


def _timeout() -> GateOutcome:
    return GateOutcome(decision="TIMEOUT", feedback=None)


VIDEO = Path("/tmp/jobs/demo/video_silent.mp4")


# ---------------------------------------------------------------------------
# APPROVE -> APPROVED (Req 4.1, 4.4)
# ---------------------------------------------------------------------------


def test_approve_returns_approved_and_shows_absolute_path() -> None:
    """APPROVE yields APPROVED and the prompt shows the ABSOLUTE path (Req 4.1, 4.4)."""
    prompt = _ScriptedPrompt([_approve()])
    out = io.StringIO()

    result = video_approval_gate(VIDEO, prompt_fn=prompt, out=out, stream=io.StringIO())

    assert isinstance(result, VideoGateResult)
    assert result.decision is VideoGateDecision.APPROVED
    assert result.feedback is None
    # Req 4.1: the request displays the absolute video file path.
    assert str(VIDEO.resolve()) in prompt.prompts[0]


# ---------------------------------------------------------------------------
# REJECT -> REJECTED, artifacts untouched (Req 4.7)
# ---------------------------------------------------------------------------


def test_reject_returns_rejected_with_message_and_touches_nothing() -> None:
    """REJECT yields REJECTED with a rejection message; nothing generated (Req 4.7)."""
    prompt = _ScriptedPrompt([_reject()])
    out = io.StringIO()

    result = video_approval_gate(VIDEO, prompt_fn=prompt, out=out, stream=io.StringIO())

    assert result.decision is VideoGateDecision.REJECTED
    assert result.message
    assert "reject" in out.getvalue().lower()


# ---------------------------------------------------------------------------
# timeout -> TIMED_OUT (Req 4.8)
# ---------------------------------------------------------------------------


def test_timeout_returns_timed_out_and_does_not_approve() -> None:
    """A gate timeout yields TIMED_OUT, never an approval (Req 4.8)."""
    prompt = _ScriptedPrompt([_timeout()])
    out = io.StringIO()

    result = video_approval_gate(VIDEO, prompt_fn=prompt, out=out, stream=io.StringIO())

    assert result.decision is VideoGateDecision.TIMED_OUT
    assert result.decision is not VideoGateDecision.APPROVED
    assert "300" in out.getvalue()  # default 300 s timeout surfaced in the message


def test_default_timeout_is_300_seconds() -> None:
    """The video gate uses a 300-second timeout budget (Req 4.8)."""
    assert VIDEO_GATE_TIMEOUT_S == 300
    prompt = _ScriptedPrompt([_approve()])
    video_approval_gate(VIDEO, prompt_fn=prompt, out=io.StringIO(), stream=io.StringIO())
    assert prompt.timeouts[0] == 300


# ---------------------------------------------------------------------------
# INVALID then APPROVE -> re-requests then APPROVED (Req 4.9)
# ---------------------------------------------------------------------------


def test_invalid_then_approve_rerequests_then_approves() -> None:
    """INVALID re-requests the decision without regenerating, then APPROVE (Req 4.9)."""
    prompt = _ScriptedPrompt([_invalid(), _approve()])
    out = io.StringIO()

    result = video_approval_gate(VIDEO, prompt_fn=prompt, out=out, stream=io.StringIO())

    assert result.decision is VideoGateDecision.APPROVED
    # Prompted twice: the invalid input triggered a re-request (Req 4.9).
    assert len(prompt.prompts) == 2


# ---------------------------------------------------------------------------
# REVISE without feedback then feedback -> REGENERATE (Req 4.5, 4.6)
# ---------------------------------------------------------------------------


def test_revise_empty_feedback_reprompts_then_regenerates_with_feedback() -> None:
    """REVISE w/o feedback re-prompts (no regen, Req 4.5); then valid feedback regenerates (Req 4.6)."""
    # First REVISE: empty feedback line -> re-prompt without regenerating.
    # Second REVISE: real feedback -> REGENERATE carrying it.
    prompt = _ScriptedPrompt([_revise(), _revise()])
    feedback = _ScriptedFeedback(["\n", "make the arrows blue\n"])
    out = io.StringIO()

    result = video_approval_gate(
        VIDEO,
        prompt_fn=prompt,
        feedback_reader=feedback,
        out=out,
        stream=io.StringIO(),
    )

    assert result.decision is VideoGateDecision.REGENERATE
    assert result.feedback == "make the arrows blue"
    # Decision was requested twice (empty-feedback REVISE re-prompted, Req 4.5).
    assert len(prompt.prompts) == 2
    assert feedback.calls == 2


def test_revise_with_feedback_regenerates_immediately() -> None:
    """REVISE with 1-2000 char feedback records it and signals REGENERATE (Req 4.6)."""
    prompt = _ScriptedPrompt([_revise()])
    feedback = _ScriptedFeedback(["slow down scene 2"])
    out = io.StringIO()

    result = video_approval_gate(
        VIDEO,
        prompt_fn=prompt,
        feedback_reader=feedback,
        out=out,
        stream=io.StringIO(),
    )

    assert result.decision is VideoGateDecision.REGENERATE
    assert result.feedback == "slow down scene 2"


# ---------------------------------------------------------------------------
# REVISE with >2000 chars -> re-prompt, not regenerate (Req 4.5/4.6 boundary)
# ---------------------------------------------------------------------------


def test_revise_feedback_over_2000_chars_reprompts_not_regenerate() -> None:
    """Feedback longer than 2000 chars is not usable -> re-prompt, then APPROVE (Req 4.5)."""
    too_long = "x" * 2001 + "\n"
    prompt = _ScriptedPrompt([_revise(), _approve()])
    feedback = _ScriptedFeedback([too_long])
    out = io.StringIO()

    result = video_approval_gate(
        VIDEO,
        prompt_fn=prompt,
        feedback_reader=feedback,
        out=out,
        stream=io.StringIO(),
    )

    # Over-long feedback did NOT regenerate; the gate re-requested a decision.
    assert result.decision is VideoGateDecision.APPROVED
    assert len(prompt.prompts) == 2


def test_revise_feedback_exactly_2000_chars_regenerates() -> None:
    """Feedback of exactly 2000 chars is the inclusive upper bound -> REGENERATE (Req 4.6)."""
    exactly = "y" * 2000
    prompt = _ScriptedPrompt([_revise()])
    feedback = _ScriptedFeedback([exactly + "\n"])

    result = video_approval_gate(
        VIDEO,
        prompt_fn=prompt,
        feedback_reader=feedback,
        out=io.StringIO(),
        stream=io.StringIO(),
    )

    assert result.decision is VideoGateDecision.REGENERATE
    assert result.feedback == exactly


def test_revise_feedback_timeout_reprompts_without_regenerating() -> None:
    """REVISE whose feedback read times out (None) re-prompts, never regenerates (Req 4.5)."""
    prompt = _ScriptedPrompt([_revise(), _reject()])
    feedback = _ScriptedFeedback([None])  # feedback read timed out / EOF

    result = video_approval_gate(
        VIDEO,
        prompt_fn=prompt,
        feedback_reader=feedback,
        out=io.StringIO(),
        stream=io.StringIO(),
    )

    assert result.decision is VideoGateDecision.REJECTED
    assert len(prompt.prompts) == 2


# ---------------------------------------------------------------------------
# Voice_Module is never invoked while awaiting a decision (Req 4.3)
# ---------------------------------------------------------------------------


def test_gate_never_invokes_voice_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """While awaiting a decision the gate performs no generation / TTS (Req 4.3).

    `video_approval_gate` imports nothing from generate_voice and only
    classifies input, so there is nothing to call. We assert by construction:
    importing the voice module and sabotaging its entry points, then running the
    gate across every non-terminal path, and confirming none fired.
    """
    import vg.generate_voice as voice

    called = {"hit": False}

    def _boom(*args, **kwargs):  # pragma: no cover - must never run
        called["hit"] = True
        raise AssertionError("Voice_Module must not be invoked while awaiting a decision")

    # Sabotage every public callable on the voice module.
    for name in dir(voice):
        obj = getattr(voice, name)
        if callable(obj) and not name.startswith("_"):
            try:
                monkeypatch.setattr(voice, name, _boom)
            except (AttributeError, TypeError):
                pass

    # Walk invalid -> revise(no feedback) -> revise(feedback) -> would regenerate.
    prompt = _ScriptedPrompt([_invalid(), _revise(), _revise()])
    feedback = _ScriptedFeedback(["\n", "add a title card"])

    result = video_approval_gate(
        VIDEO,
        prompt_fn=prompt,
        feedback_reader=feedback,
        out=io.StringIO(),
        stream=io.StringIO(),
    )

    assert result.decision is VideoGateDecision.REGENERATE
    assert called["hit"] is False
