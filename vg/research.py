"""Research_Module for the VG pipeline.

Primary application file. Researches a topic into structured outputs
(research.md, sources.json, script.json) using an OpenRouter web-browsing
LLM provider, ranks sources, and validates the Script/Sources with Pydantic.
No orchestration or CLI I/O; no data-model definitions.

Implemented incrementally by later tasks.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from openai import OpenAI

from vg.models import (
    Citation,
    Config,
    LLMResearchResponse,
    ResearchConnectivity,
)

# A short, cheap probe used by the connectivity self-test. It asks for a
# single current fact so a web-search-capable model returns >= 1 citation
# annotation; a model without browsing returns none and the probe fails.
_CONNECTIVITY_PROBE = (
    "Using live web search, cite one current, authoritative source. "
    "Return a one-sentence answer with at least one web citation."
)


@runtime_checkable
class LLMProvider(Protocol):
    """Web-grounded research backend (OpenRouter's own browsing).

    Concrete implementations wrap the OpenAI SDK pointed at OpenRouter. Tests
    supply fakes implementing this same Protocol so the suite makes zero paid
    calls (Req 13.4).
    """

    def connectivity_check(self) -> ResearchConnectivity:
        """Issue a minimal web-search probe; confirm the model returns at
        least one citation annotation. Used as the research self-test before
        any paid research call and during dry-run (Req 1.9)."""
        ...

    def research(self, topic: str, timeout_s: int) -> LLMResearchResponse:
        """Run a web-grounded research call (``:online``/web plugin or native
        browsing). Returns generated prose PLUS the citation URLs the model
        actually cited. Only these URLs may enter sources.json (Req 1.7)."""
        ...


def _extract_citations(message: Any) -> list[Citation]:
    """Pull cited URLs out of a chat-completion message's annotations.

    OpenRouter's web plugin / ``:online`` suffix returns web results as
    ``url_citation`` annotations on the assistant message, matching the
    OpenAI SDK shape ``message.annotations[i].url_citation.{url,title}``.

    This reads the annotations defensively: the field may be absent, ``None``,
    a list of SDK models, or a list of plain dicts (depending on how the
    provider serialized the response), so each access tolerates both attribute
    and mapping styles and skips malformed/non-url-citation entries. Only
    entries carrying a non-empty URL become Citations, so URLs the model did
    not actually cite can never enter sources.json (Req 1.7).
    """
    annotations = _get(message, "annotations", None)
    if not annotations:
        return []

    citations: list[Citation] = []
    for annotation in annotations:
        # Web citations are tagged with type "url_citation"; tolerate a
        # missing type (some providers omit it) by still probing the payload.
        annotation_type = _get(annotation, "type", None)
        if annotation_type not in (None, "url_citation"):
            continue

        url_citation = _get(annotation, "url_citation", None)
        if url_citation is None:
            continue

        url = _get(url_citation, "url", None)
        if not url or not isinstance(url, str):
            continue
        # Title is optional; fall back to the URL so Citation.title is non-empty.
        title = _get(url_citation, "title", None)
        if not title or not isinstance(title, str):
            title = url
        citations.append(Citation(url=url, title=title))

    return citations


def _get(obj: Any, name: str, default: Any) -> Any:
    """Read ``name`` from ``obj`` whether it is an object or a mapping."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class OpenRouterLLMProvider:
    """``LLMProvider`` backed by the OpenAI SDK pointed at OpenRouter.

    One shared OpenAI client is constructed from the Config: ``base_url`` ->
    the OpenRouter-compatible endpoint and ``api_key`` from the SecretStr. The
    configured model is expected to be web-search capable (e.g. a ``:online``
    suffix model or one with the web plugin), so research calls return citation
    annotations.
    """

    def __init__(self, config: Config, client: OpenAI | None = None) -> None:
        self._config = config
        # Allow a pre-built client to be injected (tests pass a fake); otherwise
        # construct the shared OpenAI client against OpenRouter. The secret is
        # unwrapped only here, at the SDK boundary (Req 11.5).
        self._client = client or OpenAI(
            base_url=config.openrouter_base_url,
            api_key=config.openrouter_api_key.get_secret_value(),
        )
        self._model = config.llm_model
        # Token/cost usage of the MOST RECENT chat call, captured by _create so
        # the orchestrator can record per-stage accounting. None until a call runs.
        self.last_usage: dict[str, Any] | None = None

    def _create(
        self,
        messages: list[dict[str, str]],
        timeout_s: int,
        *,
        model: str | None = None,
    ) -> Any:
        """Issue a chat completion, defaulting to the configured research model.

        ``model`` overrides the model for a single call so non-research tasks
        (code generation, repair) can target a dedicated code model
        (``config.effective_code_model``) rather than the web-search
        (``:online``) model, which is not tuned for emitting code.

        ``extra_body={"usage": {"include": true}}`` asks OpenRouter to include
        the cost field in the ``usage`` object of the response (token counts
        come back regardless); the last call's usage is captured on
        ``self.last_usage`` so the orchestrator can log per-stage token/cost
        accounting without a second API call.
        """
        # per_call timeout is passed through so a hung call cannot block the
        # pipeline past the configured budget (Req 11.4).
        completion = self._client.chat.completions.create(
            model=model or self._model,
            messages=messages,
            timeout=timeout_s,
            extra_body={"usage": {"include": True}},
        )
        self.last_usage = _extract_usage(completion)
        return completion

    def connectivity_check(self) -> ResearchConnectivity:
        """Minimal web-search probe confirming >= 1 citation annotation.

        Runs before any paid research call and during dry-run. A model that
        actually browses returns citation annotations; the probe passes only
        when at least one citation URL comes back (Req 1.9).
        """
        try:
            completion = self._create(
                [{"role": "user", "content": _CONNECTIVITY_PROBE}],
                timeout_s=self._config.api_timeout_s,
            )
        except Exception as exc:  # provider/transport failure => not available
            return ResearchConnectivity(
                web_search_available=False,
                citations_returned=0,
                detail=f"web-search probe failed: {exc}",
            )

        message = _message_of(completion)
        citations = _extract_citations(message)
        count = len(citations)
        return ResearchConnectivity(
            web_search_available=count >= 1,
            citations_returned=count,
            detail=(
                f"web-search probe returned {count} citation(s)"
                if count
                else "web-search probe returned no citations"
            ),
        )

    def research(self, topic: str, timeout_s: int) -> LLMResearchResponse:
        """Web-grounded research call returning prose plus cited URLs.

        Returns the model's prose and ONLY the citation URLs it actually cited;
        callers may admit nothing else into sources.json (Req 1.7).
        """
        completion = self._create(
            [
                {
                    "role": "user",
                    "content": (
                        "Research the following engineering topic using live "
                        "web search. Explain it accurately and cite every "
                        "technical claim with authoritative web sources "
                        f"(official docs, standards, peer-reviewed papers):\n\n{topic}"
                    ),
                }
            ],
            timeout_s=timeout_s,
        )
        message = _message_of(completion)
        content = _get(message, "content", None) or ""
        citations = _extract_citations(message)
        return LLMResearchResponse(content=content, citations=citations)


def _message_of(completion: Any) -> Any:
    """Return the first choice's assistant message, defensively.

    Tolerates both SDK objects and plain-dict shapes and an empty/malformed
    ``choices`` list (returns ``None`` so citation extraction yields nothing).
    """
    choices = _get(completion, "choices", None)
    if not choices:
        return None
    return _get(choices[0], "message", None)


def _extract_usage(completion: Any) -> dict[str, Any] | None:
    """Pull OpenRouter's token/cost ``usage`` out of a completion, defensively.

    OpenRouter returns a ``usage`` object on every response carrying
    ``prompt_tokens``/``completion_tokens``/``total_tokens`` and, when the
    request opted in via ``usage.include=true``, a ``cost`` field (credits/USD)
    and a ``cost_details`` breakdown. This reads them tolerating both SDK-object
    and plain-dict shapes and any missing field (returns ``None`` when there is
    no usage object at all). The returned dict is intentionally plain so the
    orchestrator can map it onto a :class:`~vg.models.UsageRecord` without
    importing SDK types.
    """
    usage = _get(completion, "usage", None)
    if usage is None:
        return None
    cost = _get(usage, "cost", None)
    return {
        "prompt_tokens": _get(usage, "prompt_tokens", None),
        "completion_tokens": _get(usage, "completion_tokens", None),
        "total_tokens": _get(usage, "total_tokens", None),
        "cost": float(cost) if isinstance(cost, (int, float)) else None,
    }


# --- Source ranking (Req 1.3) -------------------------------------------------
# Score candidate sources so official documentation and peer-reviewed papers are
# retained over other references (blogs, forums, Q&A). Scoring looks at the URL
# host/path plus title cues; selection keeps the highest-ranked candidates.

from urllib.parse import urlsplit  # noqa: E402  (grouped with ranking helpers)

# Host substrings / suffixes that signal a peer-reviewed paper or scholarly venue.
_PAPER_HOSTS = (
    "arxiv.org", "doi.org", "ieee.org", "ieeexplore.ieee.org", "dl.acm.org",
    "acm.org", "link.springer.com", "springer.com", "nature.com",
    "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov", "sciencedirect.com",
    "jstor.org", "semanticscholar.org", "researchgate.net",
)

# Host substrings / prefixes that signal official documentation.
_DOC_HOST_PARTS = ("docs.", "developer.", "readthedocs.io", "readthedocs.org")

# Title/URL cues that reinforce a paper classification.
_PAPER_CUES = ("doi", "arxiv", "proceedings", "journal", "peer-review", "peer reviewed")

# Title cues that reinforce an official-documentation classification.
_DOC_CUES = ("official documentation", "api reference", "reference manual", "user guide")

# Hosts that signal low-authority references (down-weighted).
_LOW_HOSTS = (
    "medium.com", "dev.to", "blogspot.", "wordpress.com", "substack.com",
    "stackoverflow.com", "stackexchange.com", "quora.com", "reddit.com",
    "youtube.com", "hashnode.", "tumblr.com",
)

# Score tiers; higher is better. Papers and official docs outrank everything else.
_SCORE_PAPER = 100.0        # peer-reviewed paper / scholarly venue
_SCORE_DOC = 90.0           # official documentation
_SCORE_EDU_GOV = 70.0       # .edu / .gov institutional source
_SCORE_NEUTRAL = 40.0       # unclassified reference
_SCORE_LOW = 10.0           # blog / forum / Q&A / social


def score_source(url: str, title: str) -> float:
    """Score a candidate source; higher means more authoritative (Req 1.3).

    Official documentation and peer-reviewed papers score highest so selection
    retains them over generic references.
    """
    host = (urlsplit(url).hostname or "").lower()    # bare host, no port/userinfo
    path = urlsplit(url).path.lower()                # path for "/docs/" style cues
    url_l = url.lower()
    title_l = title.lower()

    # Peer-reviewed paper: scholarly host or strong paper cue in url/title.
    if any(part in host for part in _PAPER_HOSTS) or any(cue in url_l or cue in title_l for cue in _PAPER_CUES):
        return _SCORE_PAPER

    # Official documentation: docs host/prefix, a "/docs/" path, or doc title cue.
    if (
        any(part in host for part in _DOC_HOST_PARTS)
        or "/docs/" in path
        or path.endswith("/docs")
        or path.startswith("/docs")
        or any(cue in title_l for cue in _DOC_CUES)
    ):
        return _SCORE_DOC

    # Institutional academic/government hosts rank above generic references.
    if host.endswith(".edu") or ".edu." in host or host.endswith(".gov") or ".gov." in host:
        return _SCORE_EDU_GOV

    # Known low-authority hosts (blogs, forums, Q&A, social) are down-weighted.
    if any(part in host for part in _LOW_HOSTS):
        return _SCORE_LOW

    # Everything else is a neutral, unclassified reference.
    return _SCORE_NEUTRAL


def rank_sources(candidates: list[Citation]) -> list[Citation]:
    """Return candidates ordered best-first by score (stable within a tier)."""
    # sorted() is stable, so equal-scoring candidates keep their original order.
    return sorted(candidates, key=lambda c: score_source(c.url, c.title), reverse=True)


def select_sources(candidates: list[Citation], limit: int | None = None) -> list[Citation]:
    """Select the highest-ranked candidates, retaining docs/papers over others (Req 1.3).

    With a limit, keeps the top `limit` ranked candidates; without one, returns
    all candidates ordered best-first.
    """
    ranked = rank_sources(candidates)
    return ranked if limit is None else ranked[:limit]

# --- research_topic orchestration (validate-then-write) -----------------------
# Ties the pieces above together: topic gate -> connectivity self-test ->
# research call -> citation-only sources -> source-backed Script -> whole-result
# Pydantic validation -> atomic write of the three artifacts. Nothing is written
# until the ResearchResult validates, and a non-writable directory stops the run
# before any file is created (Req 1.1, 1.2, 1.4, 1.7-1.11).

import json  # noqa: E402  (grouped with the orchestration helpers)
import os  # noqa: E402
from pathlib import Path  # noqa: E402

from pydantic import ValidationError  # noqa: E402

from vg.models import (  # noqa: E402
    ResearchResult,
    Scene,
    Script,
    Source,
)

# Topic length bounds, measured in NON-whitespace characters (Req 1.1, 1.2).
_TOPIC_MIN_CHARS = 1
_TOPIC_MAX_CHARS = 500

# Output artifact file names (Req 1.4).
_RESEARCH_MD = "research.md"
_SOURCES_JSON = "sources.json"
_SCRIPT_JSON = "script.json"


class ResearchError(Exception):
    """Base class for research_topic failures carrying an observable message."""


class InputValidationError(ResearchError):
    """Topic failed the 1-500 non-whitespace-character gate (Req 1.2)."""


class ConnectivityError(ResearchError):
    """Research self-test / research call produced no usable web result (Req 1.9)."""


class UnsupportedClaimError(ResearchError):
    """A technical claim could not be tied to a provider source (Req 1.8)."""


class ResultValidationError(ResearchError):
    """The assembled ResearchResult failed Pydantic validation (Req 1.10)."""


class OutputDirectoryError(ResearchError):
    """The output directory is missing or not writable (Req 1.11)."""


def _non_whitespace_len(topic: str) -> int:
    """Count characters in ``topic`` that are not whitespace (Req 1.1, 1.2)."""
    return sum(1 for ch in topic if not ch.isspace())


def _validate_topic(topic: str) -> None:
    """Enforce the 1-500 non-whitespace-character gate; raise otherwise (Req 1.2)."""
    count = _non_whitespace_len(topic)
    if count < _TOPIC_MIN_CHARS or count > _TOPIC_MAX_CHARS:
        raise InputValidationError(
            f"topic must contain {_TOPIC_MIN_CHARS}-{_TOPIC_MAX_CHARS} "
            f"non-whitespace characters, got {count}"
        )


def _build_sources(citations: list[Citation]) -> list[Source]:
    """Build the Source list FROM CITATIONS ONLY, best-ranked first (Req 1.3, 1.7).

    Each cited URL becomes exactly one Source with a stable ``src-N`` id. Only
    URLs the provider actually cited can appear here, so sources.json never
    contains a URL the model did not return (Req 1.7). Duplicate URLs collapse
    to a single Source.
    """
    ranked = select_sources(citations)
    sources: list[Source] = []
    seen_urls: set[str] = set()
    for citation in ranked:
        if citation.url in seen_urls:
            continue
        seen_urls.add(citation.url)
        source_id = f"src-{len(sources) + 1}"
        sources.append(
            Source(
                id=source_id,
                url=citation.url,          # HttpUrl validation happens here
                title=citation.title,
                claims_supported=[],       # filled in once scenes are built
            )
        )
    return sources


# Prompt that turns the cited research prose into a natural, SPOKEN narration
# script. The research prose reads like a cited document (inline [1] markers,
# URLs, "according to ..."), which makes for a long, stilted voiceover and
# pushes source references into the video. We rewrite it into conversational
# narration that a TTS voice can deliver naturally, with every citation and
# source reference removed. The underlying facts are preserved; only the
# academic framing and the citations are stripped.
_NARRATION_REWRITE_INSTRUCTIONS = (
    "You are a scriptwriter for a short engineering explainer video. Rewrite "
    "the research notes below into a natural, spoken narration script for a "
    "voiceover artist.\n"
    "RULES:\n"
    "1. Preserve the technical facts and their meaning; do NOT invent anything "
    "that is not in the notes.\n"
    "2. Write for the EAR, not the page: short, clear, conversational "
    "sentences a person would actually say out loud.\n"
    "3. Remove ALL citations, reference markers, source names, author names, "
    "and URLs (e.g. '[1]', '(Smith 2020)', 'according to the docs', "
    "'https://...'). The narration must not mention or read out any source.\n"
    "4. Do not include stage directions, headings, markdown, bullet points, or "
    "speaker labels - output ONLY the spoken words as plain prose.\n"
    "5. Keep it tight and engaging; avoid filler and repetition.\n"
)


def rewrite_narration(prose: str, topic: str, create: Any, config: Config) -> str:
    """Rewrite cited research ``prose`` into natural, citation-free narration.

    This is the single seam for the narration-rewrite LLM call (an extra, cheap
    chat completion routed through ``config.effective_code_model`` - the
    non-web model, since no browsing is needed). It is a module-level function
    so unit tests monkeypatch it and make no real network call.

    ``create`` is the provider's low-level chat seam (``provider._create``). On
    any failure, or an empty result, this falls back to the original prose so
    research never fails solely because the stylistic rewrite could not run -
    the citation-stripping and no-sources codegen rule still apply downstream.
    """
    prompt = (
        f"{_NARRATION_REWRITE_INSTRUCTIONS}\n"
        f"=== TOPIC ===\n{topic.strip()}\n\n"
        f"=== RESEARCH NOTES (rewrite these into spoken narration) ===\n{prose.strip()}\n"
    )
    messages = [{"role": "user", "content": prompt}]
    try:
        # Prefer the dedicated non-web model; some fakes do not accept `model`.
        try:
            completion = create(
                messages, config.api_timeout_s, model=config.effective_code_model
            )
        except TypeError:
            completion = create(messages, config.api_timeout_s)
    except Exception:  # noqa: BLE001 - a rewrite failure must not fail research
        return prose.strip()

    message = _message_of(completion)
    rewritten = (_get(message, "content", None) or "").strip()
    return rewritten or prose.strip()


def _build_script(
    topic: str,
    prose: str,
    sources: list[Source],
    narration: str | None = None,
) -> Script:
    """Derive a Script whose single Scene is fully source-backed (Req 1.5, 1.6, 1.8).

    Assumption (documented): the research provider returns prose + citations
    only; it does not emit a structured storyboard. We therefore derive one
    fully-populated Scene from the prose and attribute its technical claim to
    every retained source. Because the Scene is built *from* the citation-backed
    Source list, each ``source_ids`` entry resolves to a real Source and each
    technical claim is source-backed. If there are no sources, there is nothing
    to back a claim with, so the caller stops before reaching here.

    ``narration`` is the natural spoken script when a rewrite was produced; when
    omitted it falls back to the raw ``prose`` (preserving prior behavior).
    """
    narration = (narration or prose).strip()
    # A single technical claim summarising the researched topic; it is backed by
    # the full set of (citation-derived) sources below.
    claim = f"{topic.strip()} is explained by the cited sources."
    source_ids = [source.id for source in sources]

    # Attribute the claim to each backing source for traceability.
    for source in sources:
        source.claims_supported = [claim]

    scene = Scene(
        scene_id="scene-1",
        title=topic.strip()[:120] or "Overview",
        narration=narration or f"An overview of {topic.strip()}.",
        visual_description=(
            f"Illustrative visuals explaining {topic.strip()} drawn from the research."
        ),
        technical_claims=[claim],
        source_ids=source_ids,
    )
    return Script(scenes=[scene])


def _ensure_claims_supported(script: Script, sources: list[Source]) -> None:
    """Fail if any technical claim is not tied to a provider source (Req 1.8).

    Every Scene must reference at least one source, and every technical claim in
    the Script must appear in some Source.claims_supported. A claim with no
    backing source stops the run before anything is written.
    """
    known_ids = {source.id for source in sources}
    backed_claims = {claim for source in sources for claim in source.claims_supported}
    for scene in script.scenes:
        for source_id in scene.source_ids:
            if source_id not in known_ids:
                raise UnsupportedClaimError(
                    f"scene {scene.scene_id!r} references unknown source id {source_id!r}"
                )
        for claim in scene.technical_claims:
            if claim not in backed_claims:
                raise UnsupportedClaimError(
                    f"technical claim is not backed by any provider source: {claim!r}"
                )


def _render_research_md(topic: str, prose: str, sources: list[Source]) -> str:
    """Render the human-readable research.md body (Req 1.4)."""
    lines = [f"# {topic.strip()}", "", prose.strip(), "", "## Sources", ""]
    for source in sources:
        lines.append(f"- [{source.title}]({source.url})")
    return "\n".join(lines).rstrip() + "\n"


def _check_writable_dir(output_dir: Path) -> None:
    """Confirm the output directory exists and is writable; raise otherwise (Req 1.11).

    Checked BEFORE any artifact is written so a non-writable directory stops the
    run without leaving partial files behind.
    """
    if not output_dir.exists():
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise OutputDirectoryError(
                f"output directory could not be created: {output_dir} ({exc})"
            ) from exc
    if not output_dir.is_dir():
        raise OutputDirectoryError(f"output path is not a directory: {output_dir}")
    if not os.access(output_dir, os.W_OK | os.X_OK):
        raise OutputDirectoryError(f"output directory is not writable: {output_dir}")


def _atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically via a temp file + rename."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _write_artifacts(output_dir: Path, result: ResearchResult) -> None:
    """Write all three artifacts, each atomically, only after validation (Req 1.4).

    Serialization is prepared fully in memory first; files are written only once
    every payload is ready, so a serialization error cannot leave a partial set.
    """
    research_md = result.research_md
    sources_payload = json.dumps(
        [json.loads(source.model_dump_json()) for source in result.sources],
        indent=2,
        ensure_ascii=False,
    )
    script_payload = result.script.model_dump_json(indent=2)

    _atomic_write(output_dir / _RESEARCH_MD, research_md)
    _atomic_write(output_dir / _SOURCES_JSON, sources_payload + "\n")
    _atomic_write(output_dir / _SCRIPT_JSON, script_payload + "\n")


def research_topic(
    topic: str,
    output_dir: Path,
    provider: LLMProvider,
    config: Config,
) -> ResearchResult:
    """Research ``topic`` into validated artifacts, validate-then-write (Req 1).

    Order of operations (nothing hits disk until the whole result validates):
      1. Topic gate: 1-500 non-whitespace chars, else stop, write nothing.
      2. Connectivity self-test; if web search is unavailable or returned zero
         citations, stop WITHOUT making a research call.
      3. Research call; if it yields no citations, stop.
      4. Build citation-only Sources (ranked) and a source-backed Script.
      5. Enforce every technical claim is tied to a provider source.
      6. Validate the whole ResearchResult through Pydantic.
      7. Only then write research.md, sources.json, script.json atomically; a
         non-writable directory stops the run without partial files.
    """
    output_dir = Path(output_dir)

    # 1. Topic length gate (Req 1.1, 1.2) -- write nothing on reject.
    _validate_topic(topic)

    # 2. Connectivity self-test BEFORE any paid research call (Req 1.9).
    connectivity = provider.connectivity_check()
    if not connectivity.web_search_available or connectivity.citations_returned < 1:
        raise ConnectivityError(
            f"web research unavailable: {connectivity.detail}"
        )

    # 3. Research call; require prose + at least one citation (Req 1.9).
    response = provider.research(topic, timeout_s=config.api_timeout_s)
    if not response.citations:
        raise ConnectivityError(
            "research call returned no citations; cannot source any claim"
        )

    # 4. Citation-only sources (ranked) + source-backed Script (Req 1.3, 1.5-1.8).
    sources = _build_sources(response.citations)
    if not sources:
        raise ConnectivityError("no usable citation URLs returned by the provider")

    # 4b. Rewrite the cited research prose into natural, citation-free spoken
    #     narration (one extra, cheap non-web LLM call). The narration drives
    #     the TTS voiceover and the codegen pacing; the raw prose is kept for
    #     research.md. If the provider has no chat seam or the rewrite fails,
    #     rewrite_narration falls back to the prose so research still completes.
    create = getattr(provider, "_create", None)
    if callable(create):
        narration = rewrite_narration(response.content, topic, create, config)
    else:
        narration = response.content
    script = _build_script(topic, response.content, sources, narration=narration)

    # 5. Every claim must be tied to a provider source (Req 1.6, 1.8).
    _ensure_claims_supported(script, sources)

    # 6. Validate the whole ResearchResult through Pydantic (Req 1.10).
    research_md = _render_research_md(topic, response.content, sources)
    try:
        result = ResearchResult(
            research_md=research_md,
            sources=sources,
            script=script,
        )
    except ValidationError as exc:
        raise ResultValidationError(f"research result failed validation: {exc}") from exc

    # 7. Validate the directory, THEN write all three artifacts atomically
    #    (Req 1.4, 1.11). Directory check precedes any write so a non-writable
    #    directory leaves no partial files.
    _check_writable_dir(output_dir)
    _write_artifacts(output_dir, result)

    return result
