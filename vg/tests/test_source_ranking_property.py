"""Property test for source ranking.

Feature: engineering-video-generator, Property 4
Property 4: Source ranking retains official docs and papers over other references.
Validates: Requirements 1.3

Requirement 1.3: when researching a topic, candidate sources are ranked so that
official documentation and peer-reviewed papers are retained over other
references when selecting sources.

The invariant exercised here: for ANY authoritative source A (an official
documentation page OR a peer-reviewed paper) and ANY generic/low-authority
source B (a blog, forum, Q&A, social, or an unclassified neutral reference),

    score_source(A) > score_source(B)

and that ordering is honoured by the ranking + selection surface:

- in ``rank_sources([B, A, ...])`` the authoritative A appears before B;
- ``select_sources([...], limit=k)`` retains authoritative sources over the
  low-authority ones (an authoritative source is never dropped in favour of a
  generic one).

The generic generator is deliberately constrained so it can never accidentally
produce something that classifies as a doc or paper (no "/docs/" paths, no
"doi"/"arxiv"/"journal"/... cues in the url or title, no doc title cues), which
would otherwise make the strict inequality false.
"""
from __future__ import annotations

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from vg.models import Citation
from vg.research import (
    _DOC_CUES,
    _PAPER_CUES,
    rank_sources,
    score_source,
    select_sources,
)

# --------------------------------------------------------------------------- #
# Host pools
# --------------------------------------------------------------------------- #

# Peer-reviewed paper / scholarly venue hosts (score 100).
_PAPER_HOST_POOL = [
    "arxiv.org",
    "doi.org",
    "ieee.org",
    "ieeexplore.ieee.org",
    "dl.acm.org",
    "link.springer.com",
    "nature.com",
    "pubmed.ncbi.nlm.nih.gov",
    "sciencedirect.com",
    "jstor.org",
    "semanticscholar.org",
]

# Official-documentation hosts (score 90): docs.* / developer.* / *.readthedocs.io.
_DOC_HOST_POOL = [
    "docs.python.org",
    "docs.aws.amazon.com",
    "developer.mozilla.org",
    "developer.apple.com",
    "pydantic.readthedocs.io",
    "flask.readthedocs.io",
]

# Known low-authority hosts (score 10): blogs / forums / Q&A / social.
_LOW_HOST_POOL = [
    "medium.com",
    "dev.to",
    "stackoverflow.com",
    "stackexchange.com",
    "quora.com",
    "reddit.com",
    "youtube.com",
    "tumblr.com",
]

# Plain neutral hosts (score 40): not a doc/paper, not a known low-authority host.
# Chosen to contain no doc/paper host substrings and to not end in .edu/.gov.
_NEUTRAL_HOST_POOL = [
    "example.com",
    "acme.io",
    "widgets.net",
    "example.org",
    "foobar.co",
]


# --------------------------------------------------------------------------- #
# Text generators that stay clear of doc/paper classification cues
# --------------------------------------------------------------------------- #

# A lowercase-letter-and-space alphabet. Using words assembled from this and
# filtering out any token that contains a classification cue keeps generated
# titles/paths genuinely "generic" (never a hidden doc/paper signal).
_SAFE_ALPHABET = "abcdefghijklmnopqrstuvwxyz "

# Every substring the scorer treats as a doc or paper signal. A generic title or
# path must contain none of these, and must not contain "/docs/" (handled by not
# generating slashes). "developer." / "readthedocs" etc. are host-only, so they
# cannot appear in a title; the cue lists below are what can leak via title/url.
_FORBIDDEN_TITLE_CUES = tuple(_PAPER_CUES) + tuple(_DOC_CUES)


def _has_forbidden_cue(text: str) -> bool:
    """Whether ``text`` contains any doc/paper classification cue (case-folded)."""
    low = text.lower()
    return any(cue in low for cue in _FORBIDDEN_TITLE_CUES)


# Generic free text (titles): letters + spaces only, no classification cues.
_GENERIC_TEXT = st.text(alphabet=_SAFE_ALPHABET, min_size=1, max_size=40).filter(
    lambda s: s.strip() != "" and not _has_forbidden_cue(s)
)

# A generic URL path segment: letters only (no slashes, so no "/docs/"), no cues.
_GENERIC_PATH_SEG = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz", min_size=0, max_size=20
).filter(lambda s: not _has_forbidden_cue(s))

# Arbitrary titles for authoritative sources: anything goes, the host alone
# already pins the classification, so no filtering is required here.
_ANY_TEXT = st.text(min_size=1, max_size=40).filter(lambda s: s.strip() != "")


# --------------------------------------------------------------------------- #
# Citation strategies
# --------------------------------------------------------------------------- #


@st.composite
def _authoritative_citation(draw: st.DrawFn) -> Citation:
    """An official-documentation OR peer-reviewed-paper Citation (score 90/100).

    A host is drawn from the doc or paper pools; the path and title are
    arbitrary because the host alone fixes the authoritative classification.
    """
    host = draw(st.sampled_from(_DOC_HOST_POOL + _PAPER_HOST_POOL))
    path_seg = draw(st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789/-._", max_size=30))
    scheme = draw(st.sampled_from(["https", "http"]))
    title = draw(_ANY_TEXT)
    url = f"{scheme}://{host}/{path_seg}"
    return Citation(url=url, title=title)


@st.composite
def _generic_citation(draw: st.DrawFn) -> Citation:
    """A generic/low-authority Citation (known low host => 10, or neutral => 40).

    Deliberately constrained so it can never classify as a doc or paper:
    - host is a known low-authority host OR a plain neutral host (never docs.*/
      developer.*/readthedocs/.edu/.gov/a scholarly host);
    - the path has no slash beyond the leading one, so no "/docs/" cue;
    - neither path nor title contains any doc/paper cue.
    """
    host = draw(st.sampled_from(_LOW_HOST_POOL + _NEUTRAL_HOST_POOL))
    path_seg = draw(_GENERIC_PATH_SEG)
    scheme = draw(st.sampled_from(["https", "http"]))
    title = draw(_GENERIC_TEXT)
    url = f"{scheme}://{host}/{path_seg}"
    citation = Citation(url=url, title=title)

    # Guard the invariant at the source: the generic candidate must genuinely be
    # neutral or low (never doc/paper/edu/gov). Shrinks away any edge case the
    # constraints above did not already exclude.
    assume(score_source(citation.url, citation.title) in (10.0, 40.0))
    return citation


# --------------------------------------------------------------------------- #
# Property 4
# --------------------------------------------------------------------------- #


@settings(max_examples=200)
@given(authoritative=_authoritative_citation(), generic=_generic_citation())
def test_authoritative_scores_strictly_above_generic(
    authoritative: Citation, generic: Citation
) -> None:
    """Feature: engineering-video-generator, Property 4.

    For any authoritative source A (official doc or peer-reviewed paper) and any
    generic/low-authority source B, score_source(A) > score_source(B) (Req 1.3).
    """
    score_a = score_source(authoritative.url, authoritative.title)
    score_b = score_source(generic.url, generic.title)
    assert score_a > score_b


@settings(max_examples=200)
@given(
    authoritative=_authoritative_citation(),
    generic=_generic_citation(),
    extras=st.lists(_generic_citation(), max_size=4),
)
def test_rank_places_authoritative_before_generic(
    authoritative: Citation, generic: Citation, extras: list[Citation]
) -> None:
    """Feature: engineering-video-generator, Property 4.

    Ranking a mixed candidate list places the authoritative source ahead of
    every generic/low-authority source, regardless of input order (Req 1.3).
    """
    # Put the generic candidates first so order alone cannot satisfy the check.
    generics = [generic, *extras]
    candidates = [*generics, authoritative]
    ranked = rank_sources(candidates)

    # Identity-based position lookup (Citation is an unhashable-by-value
    # dataclass, and generated candidates can be equal, so compare by identity).
    auth_pos = next(i for i, c in enumerate(ranked) if c is authoritative)
    for low in generics:
        low_pos = next(i for i, c in enumerate(ranked) if c is low)
        assert auth_pos < low_pos


@settings(max_examples=200)
@given(
    authoritatives=st.lists(_authoritative_citation(), min_size=1, max_size=4),
    generics=st.lists(_generic_citation(), min_size=1, max_size=4),
)
def test_select_retains_authoritative_over_generic(
    authoritatives: list[Citation], generics: list[Citation]
) -> None:
    """Feature: engineering-video-generator, Property 4.

    When selecting a limited number of sources, authoritative sources are
    retained over generic ones: with a limit equal to the authoritative count,
    selection keeps exactly the authoritative sources and drops the generics
    (Req 1.3).
    """
    candidates = [*generics, *authoritatives]  # generics first; order must not matter
    limit = len(authoritatives)

    selected = select_sources(candidates, limit=limit)

    # Every retained source is authoritative (score >= 90); no generic survives.
    assert len(selected) == limit
    for c in selected:
        assert score_source(c.url, c.title) >= 90.0
