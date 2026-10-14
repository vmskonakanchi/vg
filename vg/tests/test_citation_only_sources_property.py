"""Property test for citation-only sources.

Feature: engineering-video-generator, Property 3
Property 3: Sources never contain a URL the provider did not cite.
Validates: Requirements 1.7

Requirement 1.7: on success, ``research_topic`` writes ``sources.json``
containing ONLY URLs that were returned as citations by the provider. The
implementation (`_build_sources`) builds the Source list from citations alone
(dedup by URL, best-ranked first), so no URL the model did not cite can ever
appear.

The invariant exercised here, for an arbitrary non-empty list of provider
citations:

    { source.url for source in result.sources } ⊆ { citation.url ... }

i.e. every URL that lands in the written ``sources.json`` (and in the returned
``ResearchResult.sources``) traces back to a URL the fake provider actually
cited. The reverse is deliberately NOT required: dedup / ranking / selection
may legitimately drop some citations, so the retained set can be a strict
subset -- but it may never grow beyond the cited set.

HttpUrl normalization
---------------------
``Source.url`` is a pydantic ``HttpUrl``, which normalizes its input (e.g. it
appends a trailing slash to a bare-host URL like ``https://example.com`` ->
``https://example.com/``, and lower-cases the host). A raw string compare
against the citation URL would therefore spuriously fail on pure formatting
differences. To keep the subset check about the *identity* of the cited URL and
not its formatting, both sides are run through the same normalization
(`_norm`) before comparison. Generated citation URLs are always valid
``HttpUrl`` inputs (scheme + host [+ path]) so Source construction never raises
a validation error.
"""
from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import HttpUrl, SecretStr

from vg.models import Citation, Config, LLMResearchResponse, ResearchConnectivity
from vg.research import research_topic

# --------------------------------------------------------------------------- #
# URL normalization
# --------------------------------------------------------------------------- #


def _norm(url: str) -> str:
    """Normalize a URL the same way on both sides of the subset check.

    ``Source.url`` is a pydantic ``HttpUrl`` that may reformat its input (append
    a trailing slash to a bare host, lower-case the host, etc.). Running both
    the cited URL and the written source URL through ``HttpUrl`` and then
    stripping a trailing slash collapses those formatting differences so the
    comparison tests URL *identity*, not spelling.
    """
    normalized = str(HttpUrl(url))
    return normalized.rstrip("/")


# --------------------------------------------------------------------------- #
# Fake provider (no network, no OpenAI client)
# --------------------------------------------------------------------------- #


@dataclass
class _FakeProvider:
    """LLMProvider test double returning a fixed set of citations.

    Connectivity always passes (web search available, >= 1 citation) and
    ``research()`` echoes the supplied citations plus some prose, so the
    orchestration reaches the citation-only source-building step.
    """

    citations: list[Citation]
    research_calls: int = field(default=0)

    def connectivity_check(self) -> ResearchConnectivity:
        return ResearchConnectivity(
            web_search_available=True,
            citations_returned=len(self.citations),
            detail="fake web-search probe ok",
        )

    def research(self, topic: str, timeout_s: int) -> LLMResearchResponse:
        self.research_calls += 1
        return LLMResearchResponse(
            content="Prose explaining the researched topic with cited claims.",
            citations=list(self.citations),
        )


def _config() -> Config:
    """Build a Config without touching the real environment / .env."""
    return Config(
        openrouter_api_key=SecretStr("test-key"),
        llm_model="some-model:online",
        tts_provider="x",
        tts_model="y",
        tts_voice="z",
        _env_file=None,
    )


# --------------------------------------------------------------------------- #
# Citation strategy over valid HttpUrls
# --------------------------------------------------------------------------- #

# Host labels: lowercase letters/digits so the generated host is a valid,
# non-empty domain (keeps HttpUrl happy without needing to filter).
_HOST_LABEL = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=12
)

# Path segments: URL-safe characters, no slashes added here (joined with "/").
_PATH_SEG = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789-._", min_size=1, max_size=12
)


@st.composite
def _url(draw: st.DrawFn) -> str:
    """A valid HttpUrl input: scheme (http/https) + host [+ optional path]."""
    scheme = draw(st.sampled_from(["https", "http"]))
    labels = draw(st.lists(_HOST_LABEL, min_size=1, max_size=3))
    tld = draw(st.sampled_from(["com", "org", "net", "io", "dev", "edu"]))
    host = ".".join([*labels, tld])
    segments = draw(st.lists(_PATH_SEG, min_size=0, max_size=3))
    path = "/" + "/".join(segments) if segments else ""
    return f"{scheme}://{host}{path}"


@st.composite
def _citation(draw: st.DrawFn) -> Citation:
    """A Citation with a valid HttpUrl and an arbitrary (non-empty) title."""
    url = draw(_url())
    title = draw(st.text(min_size=1, max_size=60).filter(lambda s: s.strip() != ""))
    return Citation(url=url, title=title)


# --------------------------------------------------------------------------- #
# Property 3
# --------------------------------------------------------------------------- #


# ``function_scoped_fixture`` is suppressed because we deliberately create a
# fresh per-example temp dir inside the test body (not via tmp_path) so each
# generated example writes into its own clean directory.
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(citations=st.lists(_citation(), min_size=1, max_size=8))
def test_sources_are_a_subset_of_cited_urls(citations: list[Citation]) -> None:
    """Feature: engineering-video-generator, Property 3.

    For an arbitrary non-empty list of provider citations, every URL written to
    ``sources.json`` (and in the returned ``ResearchResult.sources``) is one the
    provider actually cited: ``sources_urls ⊆ cited_urls`` (Req 1.7). No source
    URL may appear that the provider did not cite. The subset may be strict --
    dedup / ranking / selection are allowed to drop citations -- but it can
    never grow beyond the cited set.
    """
    provider = _FakeProvider(citations=citations)
    cited_urls = {_norm(c.url) for c in citations}

    with tempfile.TemporaryDirectory() as tmp:
        output_dir = Path(tmp)
        result = research_topic("TCP congestion control", output_dir, provider, _config())

        # URLs as persisted to sources.json on disk.
        written = json.loads((output_dir / "sources.json").read_text())
        written_urls = {_norm(s["url"]) for s in written}

    # URLs on the returned ResearchResult.sources.
    returned_urls = {_norm(str(s.url)) for s in result.sources}

    # Core invariant (Req 1.7): both the written and returned source URLs are a
    # subset of the cited URLs -- nothing the provider did not cite appears.
    assert written_urls <= cited_urls, (
        f"sources.json contains un-cited URL(s): {written_urls - cited_urls}"
    )
    assert returned_urls <= cited_urls, (
        f"result.sources contains un-cited URL(s): {returned_urls - cited_urls}"
    )

    # The two views agree (disk and in-memory describe the same source set).
    assert written_urls == returned_urls

    # Every retained source traces to a citation; the reverse (every citation
    # retained) is intentionally NOT asserted -- dedup/ranking may drop some.
    assert returned_urls, "at least one cited source must be retained"
