"""Property test for topic validation length bounds.

Feature: engineering-video-generator, Property 1
Property 1: Topic validation respects the non-whitespace length bounds.
Validates: Requirements 1.2

``research_topic`` gates the topic on its NON-whitespace character count: a
topic is accepted iff it has between 1 and 500 non-whitespace characters,
otherwise ``InputValidationError`` is raised and NONE of ``research.md``,
``sources.json``, or ``script.json`` are written (Req 1.1, 1.2).

The invariant exercised here is a biconditional at the topic gate:

    1 <= non_whitespace_len(topic) <= 500
        iff  research_topic(topic, ...) passes the topic gate

i.e. for an in-bounds topic the gate does not raise ``InputValidationError``
(and, with a good fake provider, the run proceeds past it); for an
out-of-bounds topic (0 or > 500 non-whitespace characters, including
whitespace-only strings of any length) the gate raises
``InputValidationError`` and writes no artifacts.

A FAKE ``LLMProvider`` with valid connectivity and >= 1 citation is used so
accepted topics clear the gate without any network call; no real OpenAI client
is constructed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import SecretStr

from vg.models import Citation, Config, LLMResearchResponse, ResearchConnectivity
from vg.research import InputValidationError, _non_whitespace_len, research_topic

_ARTIFACTS = ("research.md", "sources.json", "script.json")

_TOPIC_MIN = 1
_TOPIC_MAX = 500

# Whitespace characters that do NOT count toward the length bound. ``str.isspace``
# (used by ``_non_whitespace_len``) treats all of these as whitespace.
_WHITESPACE = " \t\n\r\f\v"


# --------------------------------------------------------------------------- #
# Fake provider / config (no network, no real OpenAI client)
# --------------------------------------------------------------------------- #


@dataclass
class _FakeProvider:
    """LLMProvider test double: no network, records whether research() ran."""

    connectivity: ResearchConnectivity
    response: LLMResearchResponse
    research_calls: int = field(default=0)

    def connectivity_check(self) -> ResearchConnectivity:
        return self.connectivity

    def research(self, topic: str, timeout_s: int) -> LLMResearchResponse:
        self.research_calls += 1
        return self.response


def _good_provider() -> _FakeProvider:
    """A fake provider whose connectivity + citations let accepted topics pass."""
    return _FakeProvider(
        connectivity=ResearchConnectivity(
            web_search_available=True, citations_returned=2, detail="ok"
        ),
        response=LLMResearchResponse(
            content="An explanation grounded in the cited sources.",
            citations=[
                Citation(url="https://www.rfc-editor.org/rfc/rfc9293", title="RFC 9293"),
                Citation(url="https://docs.python.org/3/", title="Python Docs"),
            ],
        ),
    )


def _config() -> Config:
    # Build Config without touching the real environment/.env.
    return Config(
        openrouter_api_key=SecretStr("test-key"),
        llm_model="some-model:online",
        tts_provider="x",
        tts_model="y",
        tts_voice="z",
        _env_file=None,
    )


def _assert_no_artifacts(output_dir: Path) -> None:
    for name in _ARTIFACTS:
        assert not (output_dir / name).exists(), f"{name} must not be written on reject"
    assert not list(output_dir.glob("*.tmp")), "no partial temp files on reject"


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #

# A single non-whitespace character. Restricting to printable, non-space ASCII
# keeps each generated char contributing exactly 1 to the non-whitespace count.
_NON_WS_CHAR = st.characters(
    min_codepoint=33, max_codepoint=126  # '!' .. '~' : all printable, none whitespace
)

# Optional surrounding/interior whitespace padding (possibly empty).
_PAD = st.text(alphabet=_WHITESPACE, min_size=0, max_size=6)


@st.composite
def _topic_with_nonws_count(draw: st.DrawFn, n: int) -> str:
    """A topic with EXACTLY ``n`` non-whitespace chars plus arbitrary whitespace.

    Whitespace is sprinkled before, between, and after the non-whitespace
    characters so interior/surrounding whitespace is exercised without changing
    the non-whitespace count.
    """
    chars = draw(st.lists(_NON_WS_CHAR, min_size=n, max_size=n))
    parts = [draw(_PAD)]
    for ch in chars:
        parts.append(ch)
        parts.append(draw(_PAD))
    topic = "".join(parts)
    # Invariant the generator must uphold for the test to be meaningful.
    assert _non_whitespace_len(topic) == n
    return topic


# In-bounds non-whitespace counts, biased to include both boundaries (1 and 500).
_IN_BOUNDS_COUNT = st.integers(min_value=_TOPIC_MIN, max_value=_TOPIC_MAX)

# Out-of-bounds counts: 0 (empty/whitespace-only) or above the max.
_OVER_COUNT = st.integers(min_value=_TOPIC_MAX + 1, max_value=_TOPIC_MAX + 60)


# --------------------------------------------------------------------------- #
# Property 1 - accepted topics clear the gate
# --------------------------------------------------------------------------- #


@settings(max_examples=120, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(count=_IN_BOUNDS_COUNT, data=st.data())
def test_in_bounds_topic_passes_the_gate(
    count: int, data: st.DataObject, tmp_path: Path
) -> None:
    """Feature: engineering-video-generator, Property 1.

    A topic with 1-500 non-whitespace characters is NOT rejected at the topic
    gate; with a good fake provider the run proceeds past it (Req 1.2).
    """
    topic = data.draw(_topic_with_nonws_count(count))
    assert _TOPIC_MIN <= _non_whitespace_len(topic) <= _TOPIC_MAX

    provider = _good_provider()
    try:
        research_topic(topic, tmp_path, provider, _config())
    except InputValidationError as exc:  # pragma: no cover - property failure
        raise AssertionError(
            f"in-bounds topic ({count} non-ws chars) was rejected: {exc}"
        ) from exc
    except Exception:
        # Any non-topic-gate outcome is fine for this property: the point is
        # that the topic gate itself did not reject an in-bounds topic. A good
        # provider is supplied, so the gate is cleared regardless.
        pass

    # The topic gate was cleared, so the research call was reached.
    assert provider.research_calls >= 1


# --------------------------------------------------------------------------- #
# Property 1 - rejected topics raise and write nothing
# --------------------------------------------------------------------------- #


@settings(max_examples=120, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(count=_OVER_COUNT, data=st.data())
def test_over_long_topic_is_rejected_and_writes_nothing(
    count: int, data: st.DataObject, tmp_path: Path
) -> None:
    """Feature: engineering-video-generator, Property 1.

    A topic with more than 500 non-whitespace characters is rejected with
    ``InputValidationError`` and no artifacts are written (Req 1.2).
    """
    topic = data.draw(_topic_with_nonws_count(count))
    assert _non_whitespace_len(topic) > _TOPIC_MAX

    provider = _good_provider()
    try:
        research_topic(topic, tmp_path, provider, _config())
        raise AssertionError("over-long topic should have raised InputValidationError")
    except InputValidationError:
        pass

    assert provider.research_calls == 0  # never reached the research call
    _assert_no_artifacts(tmp_path)


@settings(max_examples=120, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(topic=st.text(alphabet=_WHITESPACE, min_size=0, max_size=600), data=st.data())
def test_whitespace_only_topic_is_rejected_and_writes_nothing(
    topic: str, data: st.DataObject, tmp_path: Path
) -> None:
    """Feature: engineering-video-generator, Property 1.

    A string that is empty or ALL whitespace (any length) has 0 non-whitespace
    characters, so it is rejected and writes no artifacts (Req 1.2).
    """
    # By construction this has zero non-whitespace characters.
    assert _non_whitespace_len(topic) == 0

    provider = _good_provider()
    try:
        research_topic(topic, tmp_path, provider, _config())
        raise AssertionError("whitespace-only topic should have raised")
    except InputValidationError:
        pass

    assert provider.research_calls == 0
    _assert_no_artifacts(tmp_path)


# --------------------------------------------------------------------------- #
# Property 1 - explicit boundary cases (1 / 500 accept, 0 / 501 reject)
# --------------------------------------------------------------------------- #


@settings(max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(count=st.sampled_from([_TOPIC_MIN, _TOPIC_MAX]), data=st.data())
def test_boundary_accepts_exactly_1_and_500(
    count: int, data: st.DataObject, tmp_path: Path
) -> None:
    """Feature: engineering-video-generator, Property 1.

    The inclusive boundaries - exactly 1 and exactly 500 non-whitespace
    characters - are accepted at the topic gate (Req 1.2).
    """
    topic = data.draw(_topic_with_nonws_count(count))
    assert _non_whitespace_len(topic) == count

    provider = _good_provider()
    try:
        research_topic(topic, tmp_path, provider, _config())
    except InputValidationError as exc:  # pragma: no cover - property failure
        raise AssertionError(
            f"boundary topic ({count} non-ws chars) was rejected: {exc}"
        ) from exc
    except Exception:
        pass

    assert provider.research_calls >= 1


@settings(max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(count=st.sampled_from([0, _TOPIC_MAX + 1]), data=st.data())
def test_boundary_rejects_0_and_501(
    count: int, data: st.DataObject, tmp_path: Path
) -> None:
    """Feature: engineering-video-generator, Property 1.

    Just outside the inclusive boundaries - 0 and 501 non-whitespace
    characters - the topic is rejected and writes no artifacts (Req 1.2).
    """
    topic = data.draw(_topic_with_nonws_count(count))
    assert _non_whitespace_len(topic) == count

    provider = _good_provider()
    try:
        research_topic(topic, tmp_path, provider, _config())
        raise AssertionError(f"topic with {count} non-ws chars should be rejected")
    except InputValidationError:
        pass

    assert provider.research_calls == 0
    _assert_no_artifacts(tmp_path)
