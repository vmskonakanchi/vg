"""Unit tests for shared gate normalization and classification.

Covers `classify_gate_input` (the pure normalize + classify routine) and the
`prompt_gate` orchestration scaffolding.

Validates: Requirements 4.2, 4.8, 4.9, 6.2, 6.6

The gate accepts only the case-insensitive, whitespace-trimmed values APPROVE,
REVISE, or REJECT (Req 4.2, 6.2). Empty input, whitespace-only input,
unrecognized values, None, and timeout are NEVER an approval (Req 4.8, 4.9, 6.6).
"""
import pytest

from vg.main import classify_gate_input, prompt_gate
from vg.models import GateOutcome


# ---------------------------------------------------------------------------
# classify_gate_input - recognized decisions (Req 4.2, 6.2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        # exact, canonical casing
        ("APPROVE", "APPROVE"),
        ("REVISE", "REVISE"),
        ("REJECT", "REJECT"),
        # lowercase and mixed casing fold to the canonical decision
        ("approve", "APPROVE"),
        ("revise", "REVISE"),
        ("reject", "REJECT"),
        ("Approve", "APPROVE"),
        ("rEvIsE", "REVISE"),
        ("ReJeCt", "REJECT"),
        # surrounding whitespace (spaces, tabs, newlines) is trimmed
        ("  APPROVE  ", "APPROVE"),
        ("\tapprove\n", "APPROVE"),
        ("\n  revise\t", "REVISE"),
        (" reject ", "REJECT"),
    ],
)
def test_recognized_decisions_classify_case_insensitively(raw: str, expected: str) -> None:
    """APPROVE/REVISE/REJECT classify regardless of casing/whitespace (Req 4.2, 6.2)."""
    outcome = classify_gate_input(raw)
    assert isinstance(outcome, GateOutcome)
    assert outcome.decision == expected
    # feedback capture belongs to the video-gate flow (task 11.3), not here.
    assert outcome.feedback is None


# ---------------------------------------------------------------------------
# classify_gate_input - never-approval inputs (Req 4.9, 6.6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "",                 # empty string
        " ",                # single space
        "   ",              # multiple spaces
        "\t",               # tab only
        "\n",               # newline only
        "  \t\n ",          # mixed whitespace only
        "yes",              # unrecognized token
        "y",                # unrecognized token
        "ok",               # unrecognized token
        "approved",         # near-miss, not an exact value
        "approve please",   # extra words
        "APPROVE REJECT",   # two tokens
        "1",                # numeric
        "accept",           # synonym, still unrecognized
    ],
)
def test_empty_whitespace_and_unrecognized_are_never_approval(raw: str) -> None:
    """Empty/whitespace/unrecognized input is INVALID, never APPROVE (Req 4.9, 6.6)."""
    outcome = classify_gate_input(raw)
    assert outcome.decision == "INVALID"
    assert outcome.decision != "APPROVE"
    assert outcome.feedback is None


def test_none_input_is_invalid_and_never_approval() -> None:
    """None (no captured input at this layer) is INVALID, never APPROVE (Req 4.9, 6.6)."""
    outcome = classify_gate_input(None)
    assert outcome.decision == "INVALID"
    assert outcome.decision != "APPROVE"
    assert outcome.feedback is None


# ---------------------------------------------------------------------------
# prompt_gate - orchestration scaffolding (Req 4.2, 4.8, 6.2, 6.6)
# ---------------------------------------------------------------------------


def test_prompt_gate_delegates_classification_on_timely_input() -> None:
    """prompt_gate classifies a timely line via classify_gate_input (Req 4.2, 6.2)."""
    # reader returns a line immediately, simulating timely user input.
    outcome = prompt_gate(
        "decision> ",
        timeout_s=300,
        reader=lambda _stream, _timeout: "  approve\n",
    )
    assert outcome.decision == "APPROVE"
    assert outcome.feedback is None


def test_prompt_gate_timeout_is_never_approval() -> None:
    """A timeout (reader returns None) yields TIMEOUT, never APPROVE (Req 4.8, 6.6)."""
    # reader returning None models "no input within the timeout budget".
    outcome = prompt_gate(
        "decision> ",
        timeout_s=300,
        reader=lambda _stream, _timeout: None,
    )
    assert outcome.decision == "TIMEOUT"
    assert outcome.decision != "APPROVE"
    assert outcome.feedback is None


def test_prompt_gate_unrecognized_line_is_invalid() -> None:
    """prompt_gate maps an unrecognized line to INVALID, never approval (Req 4.9, 6.6)."""
    outcome = prompt_gate(
        "decision> ",
        timeout_s=300,
        reader=lambda _stream, _timeout: "maybe\n",
    )
    assert outcome.decision == "INVALID"
    assert outcome.decision != "APPROVE"
