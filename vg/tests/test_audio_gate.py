"""Unit tests for the audio approval gate flow (`audio_approval_gate`).

Validates: Requirements 6.3, 6.4, 6.5, 6.6, 6.7

The audio gate runs after voiceover validation. It displays the absolute audio
path and requests an Approval_Decision, driving its own bounded REVISE/REJECT
regeneration loop and returning a terminal `AudioGateResult`:

- APPROVE                       -> APPROVED (orchestrator proceeds to assembly, Req 6.4)
- REVISE / REJECT               -> regenerate the voiceover and request a NEW
                                   decision, up to 3 regeneration cycles (Req 6.5)
- timeout (120 s) / empty /     -> NOT approved; assembly not invoked; RE-REQUEST
  unrecognized                     the decision WITHOUT consuming a cycle (Req 6.6)
- 3 cycles reached w/o APPROVE  -> NOT_OBTAINED, "approval not obtained", latest
                                   audio preserved, assembly never invoked (Req 6.7)

The gate NEVER invokes FFmpeg assembly while awaiting a decision (Req 6.3). The
only generation it triggers is voiceover regeneration, through an injected
`regenerate` seam. These tests drive the gate with injected input sequences and
a fake regenerate seam (no real stdin, no real TTS, no real FFmpeg).
"""
import io
from pathlib import Path

from vg.main import AUDIO_GATE_MAX_CYCLES, AUDIO_GATE_TIMEOUT_S, audio_approval_gate
from vg.models import AudioGateDecision, AudioGateResult, GateOutcome


class _ScriptedPrompt:
    """A fake `prompt_fn` returning a queued sequence of GateOutcomes.

    Mirrors the real `prompt_gate` signature
    `(prompt, timeout_s, *, stream=..., reader=...)`. Records prompts and
    timeouts so tests can assert the absolute path and re-request behavior.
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


class _FakeRegenerate:
    """A fake voiceover-regeneration seam.

    Records every call and returns a fresh, deterministic audio path per call so
    tests can assert the gate tracks the latest audio and bounds the cycle count.
    """

    def __init__(self, base: Path) -> None:
        self._base = base
        self.calls = 0
        self.returned: list[Path] = []

    def __call__(self) -> Path:
        self.calls += 1
        new_path = self._base.with_name(f"voiceover_regen_{self.calls}.wav")
        self.returned.append(new_path)
        return new_path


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


AUDIO = Path("/tmp/jobs/demo/voiceover.wav")


# ---------------------------------------------------------------------------
# APPROVE immediately -> APPROVED, regenerate not called (Req 6.3, 6.4)
# ---------------------------------------------------------------------------


def test_approve_returns_approved_without_regenerating() -> None:
    """APPROVE yields APPROVED, shows the ABSOLUTE path, and never regenerates (Req 6.3, 6.4)."""
    prompt = _ScriptedPrompt([_approve()])
    regen = _FakeRegenerate(AUDIO)
    out = io.StringIO()

    result = audio_approval_gate(
        AUDIO, regen, prompt_fn=prompt, out=out, stream=io.StringIO()
    )

    assert isinstance(result, AudioGateResult)
    assert result.decision is AudioGateDecision.APPROVED
    assert result.audio_path == AUDIO
    assert result.cycles_used == 0
    # Req 6.5: no regeneration happened on an immediate approval.
    assert regen.calls == 0
    # Req 6.3: the request displays the absolute audio file path.
    assert str(AUDIO.resolve()) in prompt.prompts[0]


def test_default_timeout_and_max_cycles() -> None:
    """The audio gate uses a 120 s timeout and a 3-cycle regeneration bound (Req 6.5, 6.6)."""
    assert AUDIO_GATE_TIMEOUT_S == 120
    assert AUDIO_GATE_MAX_CYCLES == 3
    prompt = _ScriptedPrompt([_approve()])
    audio_approval_gate(
        AUDIO, _FakeRegenerate(AUDIO), prompt_fn=prompt, out=io.StringIO(), stream=io.StringIO()
    )
    assert prompt.timeouts[0] == 120


# ---------------------------------------------------------------------------
# REVISE then APPROVE -> regenerate once, then APPROVED (Req 6.5)
# ---------------------------------------------------------------------------


def test_revise_then_approve_regenerates_once_then_approves() -> None:
    """REVISE regenerates the voiceover once, then APPROVE yields APPROVED (Req 6.5)."""
    prompt = _ScriptedPrompt([_revise(), _approve()])
    regen = _FakeRegenerate(AUDIO)
    out = io.StringIO()

    result = audio_approval_gate(
        AUDIO, regen, prompt_fn=prompt, out=out, stream=io.StringIO()
    )

    assert result.decision is AudioGateDecision.APPROVED
    # Exactly one regeneration cycle consumed by the single REVISE (Req 6.5).
    assert regen.calls == 1
    assert result.cycles_used == 1
    # The approved audio is the freshly regenerated path, not the original.
    assert result.audio_path == regen.returned[-1]
    # The re-prompt after regeneration showed the NEW absolute path.
    assert str(regen.returned[-1].resolve()) in prompt.prompts[1]


def test_reject_then_approve_regenerates_once_then_approves() -> None:
    """REJECT (like REVISE) regenerates once, then APPROVE yields APPROVED (Req 6.5)."""
    prompt = _ScriptedPrompt([_reject(), _approve()])
    regen = _FakeRegenerate(AUDIO)

    result = audio_approval_gate(
        AUDIO, regen, prompt_fn=prompt, out=io.StringIO(), stream=io.StringIO()
    )

    assert result.decision is AudioGateDecision.APPROVED
    assert regen.calls == 1
    assert result.cycles_used == 1


# ---------------------------------------------------------------------------
# REJECT x3 (exhaust) -> NOT_OBTAINED, latest audio preserved (Req 6.5, 6.7)
# ---------------------------------------------------------------------------


def test_three_rejects_exhaust_returns_not_obtained_and_preserves_latest_audio() -> None:
    """3 REJECT cycles without APPROVE -> NOT_OBTAINED, latest audio preserved (Req 6.7).

    Each REJECT regenerates (3 cycles); after the 3rd regeneration the user is
    given one final decision round on the latest audio, and a 4th REJECT with
    the cycle budget exhausted terminates the gate without an APPROVE (Req 6.7).
    """
    prompt = _ScriptedPrompt([_reject(), _reject(), _reject(), _reject()])
    regen = _FakeRegenerate(AUDIO)
    out = io.StringIO()

    result = audio_approval_gate(
        AUDIO, regen, prompt_fn=prompt, out=out, stream=io.StringIO()
    )

    assert result.decision is AudioGateDecision.NOT_OBTAINED
    assert result.message == "approval not obtained"
    # Req 6.5: exactly the max of 3 regeneration cycles were consumed.
    assert regen.calls == AUDIO_GATE_MAX_CYCLES == 3
    assert result.cycles_used == 3
    # Req 6.7: the MOST RECENTLY generated audio is preserved.
    assert result.audio_path == regen.returned[-1]
    # Req 6.3/6.7: no assembly is ever invoked (there is nothing to call in the
    # gate; the message confirms assembly will not run).
    assert "not obtained" in out.getvalue().lower()


def test_mixed_revise_reject_exhaust_returns_not_obtained() -> None:
    """A mix of REVISE/REJECT also exhausts at 3 cycles -> NOT_OBTAINED (Req 6.5, 6.7)."""
    # revise, reject, revise -> 3 regenerations; a final non-APPROVE decision
    # (reject) on the exhausted budget terminates without approval (Req 6.7).
    prompt = _ScriptedPrompt([_revise(), _reject(), _revise(), _reject()])
    regen = _FakeRegenerate(AUDIO)

    result = audio_approval_gate(
        AUDIO, regen, prompt_fn=prompt, out=io.StringIO(), stream=io.StringIO()
    )

    assert result.decision is AudioGateDecision.NOT_OBTAINED
    assert regen.calls == 3
    assert result.cycles_used == 3
    assert result.audio_path == regen.returned[-1]


# ---------------------------------------------------------------------------
# TIMEOUT then APPROVE -> re-request (no regenerate), then APPROVED (Req 6.6)
# ---------------------------------------------------------------------------


def test_timeout_then_approve_rerequests_without_regenerating() -> None:
    """TIMEOUT re-requests the decision WITHOUT consuming a cycle, then APPROVE (Req 6.6)."""
    prompt = _ScriptedPrompt([_timeout(), _approve()])
    regen = _FakeRegenerate(AUDIO)
    out = io.StringIO()

    result = audio_approval_gate(
        AUDIO, regen, prompt_fn=prompt, out=out, stream=io.StringIO()
    )

    assert result.decision is AudioGateDecision.APPROVED
    # Req 6.6: a timeout is NOT a regeneration -> regenerate never called.
    assert regen.calls == 0
    assert result.cycles_used == 0
    # Prompted twice: the timeout triggered a re-request.
    assert len(prompt.prompts) == 2
    # Message indicates the previous input was not accepted (Req 6.6).
    assert "not accepted" in out.getvalue().lower()


# ---------------------------------------------------------------------------
# INVALID then APPROVE -> re-request (no cycle consumed), then APPROVED (Req 6.6)
# ---------------------------------------------------------------------------


def test_invalid_then_approve_rerequests_without_consuming_cycle() -> None:
    """INVALID (empty/unrecognized) re-requests WITHOUT consuming a cycle, then APPROVE (Req 6.6)."""
    prompt = _ScriptedPrompt([_invalid(), _approve()])
    regen = _FakeRegenerate(AUDIO)
    out = io.StringIO()

    result = audio_approval_gate(
        AUDIO, regen, prompt_fn=prompt, out=out, stream=io.StringIO()
    )

    assert result.decision is AudioGateDecision.APPROVED
    # Req 6.6: invalid input is NOT a regeneration -> regenerate never called.
    assert regen.calls == 0
    assert result.cycles_used == 0
    assert len(prompt.prompts) == 2
    assert "not accepted" in out.getvalue().lower()


def test_invalid_does_not_count_against_the_three_regeneration_cycles() -> None:
    """Interleaved INVALID/TIMEOUT never consume cycles; only REVISE/REJECT do (Req 6.5, 6.6).

    Sequence: INVALID, REVISE, TIMEOUT, REVISE, INVALID, REVISE, REJECT ->
    the three REVISE decisions consume the 3 regeneration cycles (INVALID and
    TIMEOUT only re-request, consuming no cycle), and the final REJECT on the
    exhausted budget terminates without an APPROVE.
    """
    prompt = _ScriptedPrompt(
        [_invalid(), _revise(), _timeout(), _revise(), _invalid(), _revise(), _reject()]
    )
    regen = _FakeRegenerate(AUDIO)

    result = audio_approval_gate(
        AUDIO, regen, prompt_fn=prompt, out=io.StringIO(), stream=io.StringIO()
    )

    assert result.decision is AudioGateDecision.NOT_OBTAINED
    # Only the three REVISE decisions regenerated; INVALID/TIMEOUT did not.
    assert regen.calls == 3
    assert result.cycles_used == 3
    assert result.audio_path == regen.returned[-1]


# ---------------------------------------------------------------------------
# Assembly is never invoked by the gate (Req 6.3)
# ---------------------------------------------------------------------------


def test_gate_only_outcome_regenerate_is_the_sole_side_effect() -> None:
    """The gate's only external effect is calling `regenerate`; no assembly (Req 6.3).

    `audio_approval_gate` imports nothing from the assembly path and only
    classifies input and (optionally) calls the injected regenerate seam, so
    there is nothing else for it to invoke. We confirm that across a non-trivial
    path the sole recorded side effect is regeneration.
    """
    prompt = _ScriptedPrompt([_invalid(), _revise(), _approve()])
    regen = _FakeRegenerate(AUDIO)

    result = audio_approval_gate(
        AUDIO, regen, prompt_fn=prompt, out=io.StringIO(), stream=io.StringIO()
    )

    assert result.decision is AudioGateDecision.APPROVED
    # One REVISE -> one regeneration; the INVALID added no cycle.
    assert regen.calls == 1
    assert result.cycles_used == 1
