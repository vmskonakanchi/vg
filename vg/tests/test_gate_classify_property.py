"""Property test for gate approval classification.

Feature: engineering-video-generator, Property 9
Property 9: Gate normalization approves only exact APPROVE variants.
Validates: Requirements 4.2, 4.8, 4.9, 6.2, 6.6

The gate accepts only the case-insensitive, whitespace-trimmed values APPROVE,
REVISE, or REJECT (Req 4.2, 6.2). Empty input, whitespace-only input,
unrecognized values, and None are NEVER an approval (Req 4.9, 6.6); TIMEOUT is
produced by the prompting layer, not by ``classify_gate_input`` (Req 4.8).

The invariant exercised here is a strict biconditional:

    classify_gate_input(s).decision == "APPROVE"
        iff  s.strip().upper() == "APPROVE"

i.e. an input is classified as an approval if and only if, after trimming
leading/trailing whitespace and uppercasing, it is exactly the token
``"APPROVE"``. Everything else - including the other recognized decisions
(REVISE / REJECT), unrecognized tokens, empty/whitespace-only strings, and
None - is never an approval.
"""
from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from vg.main import classify_gate_input
from vg.models import GateOutcome

# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #

# Whitespace characters the classifier trims (``str.strip`` removes all of
# these). Surrounding any token with a run of these must not change the
# classification outcome.
_WHITESPACE = " \t\n\r\f\v"

# Random surrounding whitespace (possibly empty) to wrap around a token. Kept
# short to keep examples readable while still exercising spaces/tabs/newlines.
_PAD = st.text(alphabet=_WHITESPACE, min_size=0, max_size=5)


@st.composite
def _cased_variant(draw: st.DrawFn, word: str) -> str:
    """A random mixed-case spelling of ``word`` (e.g. "approve"/"APPROVE"/"ApPrOvE")."""
    return "".join(
        ch.upper() if draw(st.booleans()) else ch.lower() for ch in word
    )


@st.composite
def _padded_variant(draw: st.DrawFn, word: str) -> str:
    """A random-case spelling of ``word`` wrapped in random surrounding whitespace."""
    core = draw(_cased_variant(word))
    return draw(_PAD) + core + draw(_PAD)


# Arbitrary strings whose trimmed+uppercased form is NOT one of the three
# recognized decisions - these must always classify to INVALID (never approval).
_NON_DECISION_TEXT = st.text(max_size=30).filter(
    lambda s: s.strip().upper() not in {"APPROVE", "REVISE", "REJECT"}
)

# Empty / whitespace-only strings: trimming collapses them to "" (never approval).
_WHITESPACE_ONLY = st.text(alphabet=_WHITESPACE, min_size=0, max_size=8)


# --------------------------------------------------------------------------- #
# Property 9
# --------------------------------------------------------------------------- #


@settings(max_examples=300)
@given(s=st.text(max_size=40))
def test_approve_iff_normalizes_to_approve(s: str) -> None:
    """Feature: engineering-video-generator, Property 9.

    For any string s, the classifier approves if and only if the trimmed,
    uppercased input is exactly "APPROVE" (Req 4.2, 4.9, 6.2, 6.6).
    """
    outcome = classify_gate_input(s)
    assert isinstance(outcome, GateOutcome)

    is_approve = outcome.decision == "APPROVE"
    normalizes_to_approve = s.strip().upper() == "APPROVE"
    assert is_approve == normalizes_to_approve
    # Approval never carries feedback at this layer (task 11.3 handles REVISE).
    assert outcome.feedback is None


@settings(max_examples=100)
@given(s=_padded_variant("approve"))
def test_approve_variants_classify_as_approve(s: str) -> None:
    """Feature: engineering-video-generator, Property 9.

    Any casing of "approve" with arbitrary surrounding whitespace classifies as
    APPROVE (Req 4.2, 6.2).
    """
    outcome = classify_gate_input(s)
    assert outcome.decision == "APPROVE"
    assert outcome.feedback is None


@settings(max_examples=100)
@given(word=st.sampled_from(["revise", "reject"]), data=st.data())
def test_revise_reject_variants_are_never_approval(
    word: str, data: st.DataObject
) -> None:
    """Feature: engineering-video-generator, Property 9.

    Any casing of "revise"/"reject" with surrounding whitespace classifies to
    that exact decision and is never APPROVE (Req 4.2, 6.2, 6.6).
    """
    s = data.draw(_padded_variant(word))
    outcome = classify_gate_input(s)
    assert outcome.decision == word.upper()
    assert outcome.decision != "APPROVE"
    assert outcome.feedback is None


@settings(max_examples=100)
@given(s=_NON_DECISION_TEXT)
def test_unrecognized_tokens_are_invalid_never_approval(s: str) -> None:
    """Feature: engineering-video-generator, Property 9.

    Any token that does not normalize to one of the three recognized decisions
    classifies to INVALID and is never APPROVE (Req 4.9, 6.6).
    """
    outcome = classify_gate_input(s)
    assert outcome.decision == "INVALID"
    assert outcome.decision != "APPROVE"
    assert outcome.feedback is None


@settings(max_examples=100)
@given(s=_WHITESPACE_ONLY)
def test_empty_and_whitespace_only_are_never_approval(s: str) -> None:
    """Feature: engineering-video-generator, Property 9.

    Empty and whitespace-only input classifies to INVALID, never APPROVE
    (Req 4.9, 6.6).
    """
    outcome = classify_gate_input(s)
    assert outcome.decision == "INVALID"
    assert outcome.decision != "APPROVE"
    assert outcome.feedback is None


def test_none_input_is_never_approval() -> None:
    """Feature: engineering-video-generator, Property 9.

    None (no input captured at this layer) classifies to INVALID, never APPROVE
    (Req 4.9, 6.6).
    """
    outcome = classify_gate_input(None)
    assert outcome.decision == "INVALID"
    assert outcome.decision != "APPROVE"
    assert outcome.feedback is None
