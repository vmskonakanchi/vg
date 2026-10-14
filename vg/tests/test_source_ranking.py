"""Unit tests for research source ranking.

Feature: engineering-video-generator, Task 5.2
Validates: Requirements 1.3

Official documentation and peer-reviewed papers must rank above generic
references (blogs, forums, Q&A) when candidate sources are scored and selected.
"""
from vg.models import Citation
from vg.research import rank_sources, score_source, select_sources

# --- representative candidates by category ------------------------------------

_PAPER = Citation(url="https://arxiv.org/abs/1706.03762", title="Attention Is All You Need")
_DOI = Citation(url="https://doi.org/10.1145/3292500", title="A Journal Article")
_EDU = Citation(url="https://cs.stanford.edu/notes", title="Course Notes")
_DOCS_HOST = Citation(url="https://docs.python.org/3/library/asyncio.html", title="asyncio")
_READTHEDOCS = Citation(url="https://pydantic.readthedocs.io/en/latest/", title="Pydantic")
_DOCS_PATH = Citation(url="https://example.com/docs/getting-started", title="Getting Started")
_BLOG = Citation(url="https://medium.com/@user/my-take", title="My Take on Things")
_QA = Citation(url="https://stackoverflow.com/questions/123", title="How do I do X?")
_NEUTRAL = Citation(url="https://example.com/article", title="Some Article")


def test_paper_outranks_blog() -> None:
    """A peer-reviewed paper scores higher than a blog post (Req 1.3)."""
    assert score_source(_PAPER.url, _PAPER.title) > score_source(_BLOG.url, _BLOG.title)


def test_official_docs_outrank_qa() -> None:
    """Official documentation scores higher than a Q&A reference (Req 1.3)."""
    assert score_source(_DOCS_HOST.url, _DOCS_HOST.title) > score_source(_QA.url, _QA.title)


def test_docs_detected_by_host_path_and_readthedocs() -> None:
    """docs.* host, /docs/ path, and *.readthedocs.io all beat a neutral ref."""
    neutral = score_source(_NEUTRAL.url, _NEUTRAL.title)
    assert score_source(_DOCS_HOST.url, _DOCS_HOST.title) > neutral
    assert score_source(_DOCS_PATH.url, _DOCS_PATH.title) > neutral
    assert score_source(_READTHEDOCS.url, _READTHEDOCS.title) > neutral


def test_paper_cues_in_title_or_url_detected() -> None:
    """doi.org and a doi title cue classify as a paper above a neutral ref."""
    assert score_source(_DOI.url, _DOI.title) > score_source(_NEUTRAL.url, _NEUTRAL.title)


def test_edu_ranks_above_blog_below_paper() -> None:
    """Institutional .edu sits above a blog but below a peer-reviewed paper."""
    edu = score_source(_EDU.url, _EDU.title)
    assert edu > score_source(_BLOG.url, _BLOG.title)
    assert edu < score_source(_PAPER.url, _PAPER.title)


def test_rank_sources_orders_docs_and_papers_first() -> None:
    """Ranking places official docs and papers ahead of generic references (Req 1.3)."""
    candidates = [_BLOG, _PAPER, _QA, _DOCS_HOST, _NEUTRAL]
    ranked = rank_sources(candidates)
    # the two authoritative sources must come before the generic references
    assert ranked[0] in (_PAPER, _DOCS_HOST)
    assert ranked[1] in (_PAPER, _DOCS_HOST)
    assert ranked[-1] in (_BLOG, _QA)


def test_select_sources_retains_authoritative_over_others() -> None:
    """Selection keeps docs/papers and drops a lower-ranked reference first (Req 1.3)."""
    selected = select_sources([_BLOG, _PAPER, _DOCS_HOST], limit=2)
    selected_urls = {c.url for c in selected}
    assert selected_urls == {_PAPER.url, _DOCS_HOST.url}
    assert _BLOG.url not in selected_urls


def test_select_sources_without_limit_returns_all_ranked() -> None:
    """Without a limit, selection returns every candidate ordered best-first."""
    candidates = [_BLOG, _PAPER, _NEUTRAL]
    selected = select_sources(candidates)
    assert {c.url for c in selected} == {c.url for c in candidates}
    assert selected[0] is _PAPER
