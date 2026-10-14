"""Property test for Scene source_ids referential integrity.

Feature: engineering-video-generator, Property 2
Property 2: Scene source_ids always resolve to existing sources.
Validates: Requirements 1.6

Every Scene.source_ids entry must reference an existing Source.id. The
ResearchResult model_validator enforces this invariant: construction succeeds
when all source_ids resolve to a known Source.id, and raises a
ValidationError when any Scene references an unknown source id.
"""
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from vg.models import ResearchResult, Scene, Script, Source

# --- generators that build consistent id sets ---------------------------------

# Identifiers used for Source.id and referenced by Scene.source_ids. Kept to a
# small-ish alphabet so the generated id pool collides/overlaps meaningfully.
_ID_ALPHABET = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-",
    min_size=1,
    max_size=12,
)

# Non-empty free text for the required string fields.
_TEXT = st.text(min_size=1, max_size=40)


@st.composite
def _valid_http_url(draw: st.DrawFn) -> str:
    """Build a syntactically valid http(s) URL for Source.url (HttpUrl)."""
    scheme = draw(st.sampled_from(["http", "https"]))
    host = draw(
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyz0123456789",
            min_size=1,
            max_size=20,
        )
    )
    tld = draw(st.sampled_from(["com", "org", "io", "dev", "net"]))
    path = draw(
        st.text(
            alphabet="abcdefghijklmnopqrstuvwxyz0123456789/-_",
            min_size=0,
            max_size=20,
        )
    )
    return f"{scheme}://{host}.{tld}/{path}"


@st.composite
def _sources(draw: st.DrawFn) -> list[Source]:
    """A non-empty list of Sources with unique ids."""
    ids = draw(
        st.lists(_ID_ALPHABET, min_size=1, max_size=6, unique=True)
    )
    sources: list[Source] = []
    for source_id in ids:
        sources.append(
            Source(
                id=source_id,
                url=draw(_valid_http_url()),
                title=draw(_TEXT),
                claims_supported=draw(st.lists(_TEXT, min_size=0, max_size=3)),
            )
        )
    return sources


@st.composite
def _scene(draw: st.DrawFn, source_id_pool: list[str]) -> Scene:
    """A Scene whose source_ids are all drawn from the given pool."""
    source_ids = draw(
        st.lists(st.sampled_from(source_id_pool), min_size=1, max_size=5)
    )
    return Scene(
        scene_id=draw(_ID_ALPHABET),
        title=draw(_TEXT),
        narration=draw(_TEXT),
        visual_description=draw(_TEXT),
        technical_claims=draw(st.lists(_TEXT, min_size=0, max_size=3)),
        source_ids=source_ids,
    )


@st.composite
def _valid_research_result(draw: st.DrawFn) -> ResearchResult:
    """A ResearchResult where every Scene.source_ids resolves to a Source.id."""
    sources = draw(_sources())
    known_ids = [source.id for source in sources]
    scenes = draw(
        st.lists(_scene(known_ids), min_size=1, max_size=5)
    )
    return ResearchResult(
        research_md=draw(_TEXT),
        sources=sources,
        script=Script(scenes=scenes),
    )


# --- Property 2 ---------------------------------------------------------------


@settings(max_examples=200)
@given(result=_valid_research_result())
def test_valid_source_ids_always_construct(result: ResearchResult) -> None:
    """Feature: engineering-video-generator, Property 2.

    When every Scene.source_ids entry references an existing Source.id, the
    ResearchResult constructs successfully and the referential-integrity
    invariant holds for every scene (Req 1.6).
    """
    known_ids = {source.id for source in result.sources}
    for scene in result.script.scenes:
        assert scene.source_ids, "each scene must reference >= 1 source"
        for source_id in scene.source_ids:
            assert source_id in known_ids


@st.composite
def _research_result_with_dangling_source_id(draw: st.DrawFn) -> dict:
    """Build raw kwargs where exactly one Scene references an unknown id.

    Returns kwargs (not a constructed model) because construction is expected
    to raise. The dangling id is guaranteed not to be any Source.id.
    """
    sources = draw(_sources())
    known_ids = {source.id for source in sources}

    # Pick a dangling id that is not among the known Source ids.
    dangling = draw(
        _ID_ALPHABET.filter(lambda candidate: candidate not in known_ids)
    )

    # Build at least one scene; one of them references the dangling id.
    scene_count = draw(st.integers(min_value=1, max_value=4))
    pool = list(known_ids)
    scenes: list[Scene] = []
    bad_index = draw(st.integers(min_value=0, max_value=scene_count - 1))
    for index in range(scene_count):
        if index == bad_index:
            # mix the dangling id with possibly-valid ids
            extra = draw(st.lists(st.sampled_from(pool), min_size=0, max_size=2))
            source_ids = draw(
                st.permutations([dangling, *extra])
            )
            source_ids = list(source_ids) or [dangling]
        else:
            source_ids = draw(
                st.lists(st.sampled_from(pool), min_size=1, max_size=3)
            )
        scenes.append(
            Scene(
                scene_id=draw(_ID_ALPHABET),
                title=draw(_TEXT),
                narration=draw(_TEXT),
                visual_description=draw(_TEXT),
                technical_claims=draw(st.lists(_TEXT, min_size=0, max_size=2)),
                source_ids=source_ids,
            )
        )

    return {
        "research_md": draw(_TEXT),
        "sources": sources,
        "script": Script(scenes=scenes),
    }


@settings(max_examples=200)
@given(kwargs=_research_result_with_dangling_source_id())
def test_dangling_source_id_rejected(kwargs: dict) -> None:
    """Feature: engineering-video-generator, Property 2.

    When any Scene references a source_id that is not present in sources, the
    ResearchResult model_validator rejects construction (Req 1.6).
    """
    # sanity: the kwargs really do contain an unresolved reference
    known_ids = {source.id for source in kwargs["sources"]}
    referenced = {
        source_id
        for scene in kwargs["script"].scenes
        for source_id in scene.source_ids
    }
    assert not referenced <= known_ids, "fixture must contain a dangling id"

    try:
        ResearchResult(**kwargs)
    except (ValidationError, ValueError):
        return
    raise AssertionError(
        "ResearchResult accepted a Scene referencing an unknown source id"
    )
