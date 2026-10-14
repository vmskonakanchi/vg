"""Property test for the artifact validity rule.

Feature: engineering-video-generator, Property 15
Property 15: Artifact validity matches the exists-nonempty-parseable rule.
Validates: Requirements 10.3

An artifact is valid iff it exists, is non-empty, and parses in its declared
format (Req 10.3). This test asserts that invariant holds across generated
inputs for every ArtifactKind:

- TEXT: a non-empty text file is valid; empty and missing files are invalid.
- PYTHON: syntactically valid source is valid; empty and malformed source are
  invalid.
- JSON_MODEL: a payload is valid iff it parses as JSON AND validates against the
  Pydantic model resolved from its filename; empty and malformed JSON, and
  schema-violating payloads, are invalid.
- MEDIA_VIDEO / MEDIA_AUDIO: valid iff the (faked) ffprobe decode succeeds and
  the stream codec type matches; empty, missing, decode-failure, and
  stream-type-mismatch are invalid. ffprobe is patched so no real subprocess
  runs.

Hypothesis + function-scoped pytest fixtures do not mix, so each example writes
its artifact under a per-example ``tempfile.TemporaryDirectory`` created inside
the test body rather than through a ``tmp_path`` fixture.
"""
import json
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from vg.main import ArtifactKind, is_valid

# --------------------------------------------------------------------------- #
# Helpers: per-example temp dirs (no pytest fixture) + a reference oracle
# --------------------------------------------------------------------------- #


@contextmanager
def _tmp_dir() -> Iterator[Path]:
    """Yield a fresh temp directory for one Hypothesis example.

    A context manager (not a pytest fixture) so it can be used per-example
    without tripping Hypothesis's function-scoped-fixture health check.
    """
    with tempfile.TemporaryDirectory() as name:
        yield Path(name)


# JSON artifact filenames whose declared Pydantic model is resolved by name via
# vg.main._adapter_for_filename.
_SCRIPT_JSON = "script.json"
_SOURCES_JSON = "sources.json"
_RENDER_REPORT_JSON = "render_report.json"
_VOICE_REPORT_JSON = "voice_report.json"


def _model_accepts(filename: str, payload: object) -> bool:
    """Reference oracle: does the model for ``filename`` validate ``payload``?

    Mirrors is_valid's JSON_MODEL branch using the SAME public adapter mapping,
    so the test asserts is_valid agrees with its own declared rule rather than a
    re-implementation of the schema.
    """
    from vg.main import _adapter_for_filename

    adapter = _adapter_for_filename(filename)
    assert adapter is not None, f"no adapter mapped for {filename!r}"
    try:
        adapter.validate_python(payload)
    except Exception:
        return False
    return True


# A deterministic ffprobe stand-in: returns a fixed streams payload so no real
# subprocess decode runs (Req 13.4 - zero external calls in the unit suite).
def _patch_ffprobe(monkeypatch, codec_type: str | None, returncode: int = 0) -> None:
    """Patch vg.main.shutil.which + subprocess.run to fake an ffprobe decode.

    ``codec_type`` is the single stream codec type the fake ffprobe reports
    (``"video"``/``"audio"``), or ``None`` to report no streams. ``returncode``
    non-zero simulates a decode failure.
    """
    monkeypatch.setattr("vg.main.shutil.which", lambda name: "/usr/bin/ffprobe")

    streams = [] if codec_type is None else [{"codec_type": codec_type}]
    payload = json.dumps({"streams": streams})

    class _Completed:
        def __init__(self) -> None:
            self.returncode = returncode
            self.stdout = payload
            self.stderr = ""

    def _run(args, **kwargs):
        assert isinstance(args, list), "ffprobe must be invoked with an argument list"
        return _Completed()

    monkeypatch.setattr("vg.main.subprocess.run", _run)


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #

# Arbitrary non-empty text (printable + whitespace, including unicode).
_NONEMPTY_TEXT = st.text(min_size=1, max_size=200).filter(lambda s: len(s) > 0)

# Valid-by-construction Python snippets (each parses + byte-compiles cleanly).
_VALID_PY_SNIPPETS = [
    "x = 1\n",
    "def f():\n    return 42\n",
    "class S:\n    pass\n",
    "from math import sqrt\n\nprint(sqrt(2))\n",
    "import json\n\ndata = {'a': [1, 2, 3]}\n",
    "for i in range(3):\n    pass\n",
    "y = [n * n for n in range(10)]\n",
    "async def g():\n    return None\n",
]

# Deliberately malformed Python snippets (each raises on py_compile).
_MALFORMED_PY_SNIPPETS = [
    "def broken(:\n    pass\n",
    "class :\n",
    "x = = 1\n",
    "if True\n    pass\n",
    "for in range(3):\n",
    "x = (1, 2\n",
]


@st.composite
def _valid_source_payload(draw: st.DrawFn) -> list[dict]:
    """A list[Source] payload that validates against the sources.json model."""
    count = draw(st.integers(min_value=1, max_value=3))
    sources = []
    for i in range(count):
        host = draw(
            st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=12)
        )
        sources.append(
            {
                "id": f"s{i}-{draw(st.integers(min_value=0, max_value=999))}",
                "url": f"https://{host}.com/doc",
                "title": draw(st.text(min_size=1, max_size=30)),
                "claims_supported": draw(st.lists(st.text(min_size=1, max_size=20), max_size=3)),
            }
        )
    return sources


@st.composite
def _valid_script_payload(draw: st.DrawFn) -> dict:
    """A Script payload that validates against the script.json model."""
    scene_count = draw(st.integers(min_value=1, max_value=3))
    scenes = []
    for i in range(scene_count):
        scenes.append(
            {
                "scene_id": f"sc{i}",
                "title": draw(st.text(min_size=1, max_size=30)),
                "narration": draw(st.text(min_size=1, max_size=60)),
                "visual_description": draw(st.text(min_size=1, max_size=60)),
                "technical_claims": draw(st.lists(st.text(min_size=1, max_size=20), max_size=3)),
                "source_ids": draw(
                    st.lists(st.text(min_size=1, max_size=10), min_size=1, max_size=3)
                ),
            }
        )
    return {"scenes": scenes}


# Payloads that parse as JSON but VIOLATE the target schema (extra="forbid",
# min_length constraints, or wrong shape).
_SCHEMA_INVALID_SCRIPT_PAYLOADS = [
    {"scenes": []},                                   # min_length=1 violated
    {"scenes": [{"scene_id": "x"}]},                  # missing required fields
    {"not_scenes": []},                               # wrong shape / missing scenes
    {"scenes": [{"scene_id": "x", "title": "t", "narration": "n",
                 "visual_description": "v", "technical_claims": [],
                 "source_ids": []}]},                 # source_ids min_length=1 violated
]

_SCHEMA_INVALID_SOURCES_PAYLOADS = [
    {"id": "s1"},                                     # object, not a list
    [{"id": "s1"}],                                   # missing url/title/claims
    [{"id": "s1", "url": "not-a-url", "title": "t", "claims_supported": []}],  # bad url
    "a string",                                       # wrong top-level type
]


# --------------------------------------------------------------------------- #
# Property 15 - TEXT
# --------------------------------------------------------------------------- #


@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(content=_NONEMPTY_TEXT)
def test_text_valid_iff_exists_nonempty(content: str) -> None:
    """Feature: engineering-video-generator, Property 15.

    A TEXT artifact is valid iff it exists and is non-empty (Req 10.3):
    non-empty content is valid; the same path empty or missing is invalid.
    """
    with _tmp_dir() as d:
        path = d / "research.md"

        # Missing file -> invalid.
        assert is_valid(path, ArtifactKind.TEXT) is False

        # Non-empty content -> valid.
        path.write_text(content, encoding="utf-8")
        assert is_valid(path, ArtifactKind.TEXT) is True

        # Empty file -> invalid.
        path.write_text("", encoding="utf-8")
        assert is_valid(path, ArtifactKind.TEXT) is False


# --------------------------------------------------------------------------- #
# Property 15 - PYTHON
# --------------------------------------------------------------------------- #


@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    valid_src=st.sampled_from(_VALID_PY_SNIPPETS),
    malformed_src=st.sampled_from(_MALFORMED_PY_SNIPPETS),
)
def test_python_valid_iff_parseable(valid_src: str, malformed_src: str) -> None:
    """Feature: engineering-video-generator, Property 15.

    A PYTHON artifact is valid iff it exists, is non-empty, and parses (Req
    10.3): valid-by-construction source is valid; empty and malformed source are
    invalid.
    """
    with _tmp_dir() as d:
        path = d / "animation.py"

        # Missing -> invalid.
        assert is_valid(path, ArtifactKind.PYTHON) is False

        # Valid syntax -> valid.
        path.write_text(valid_src, encoding="utf-8")
        assert is_valid(path, ArtifactKind.PYTHON) is True

        # Empty -> invalid.
        path.write_text("", encoding="utf-8")
        assert is_valid(path, ArtifactKind.PYTHON) is False

        # Malformed -> invalid.
        path.write_text(malformed_src, encoding="utf-8")
        assert is_valid(path, ArtifactKind.PYTHON) is False


# --------------------------------------------------------------------------- #
# Property 15 - JSON_MODEL (valid payloads)
# --------------------------------------------------------------------------- #


@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    sources=_valid_source_payload(),
    script=_valid_script_payload(),
)
def test_json_model_valid_matches_model_validation(sources: list[dict], script: dict) -> None:
    """Feature: engineering-video-generator, Property 15.

    A JSON_MODEL artifact is valid iff it parses as JSON AND validates against
    the Pydantic model resolved from its filename (Req 10.3). is_valid agrees
    with the model's own acceptance for both sources.json and script.json.
    """
    with _tmp_dir() as d:
        for filename, payload in ((_SOURCES_JSON, sources), (_SCRIPT_JSON, script)):
            path = d / filename
            path.write_text(json.dumps(payload), encoding="utf-8")
            expected = _model_accepts(filename, payload)
            assert is_valid(path, ArtifactKind.JSON_MODEL) is expected
            # Generated payloads are valid by construction.
            assert expected is True


# --------------------------------------------------------------------------- #
# Property 15 - JSON_MODEL (schema-violating / malformed / empty payloads)
# --------------------------------------------------------------------------- #


@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    bad_script=st.sampled_from(_SCHEMA_INVALID_SCRIPT_PAYLOADS),
    bad_sources=st.sampled_from(_SCHEMA_INVALID_SOURCES_PAYLOADS),
)
def test_json_model_schema_invalid_is_invalid(bad_script: object, bad_sources: object) -> None:
    """Feature: engineering-video-generator, Property 15.

    A payload that parses as JSON but violates its declared model is invalid,
    and is_valid matches the model's rejection (Req 10.3).
    """
    with _tmp_dir() as d:
        for filename, payload in ((_SCRIPT_JSON, bad_script), (_SOURCES_JSON, bad_sources)):
            path = d / filename
            path.write_text(json.dumps(payload), encoding="utf-8")
            # Oracle rejects it; is_valid must agree (both False).
            assert _model_accepts(filename, payload) is False
            assert is_valid(path, ArtifactKind.JSON_MODEL) is False


@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    filename=st.sampled_from([_SOURCES_JSON, _SCRIPT_JSON, _RENDER_REPORT_JSON, _VOICE_REPORT_JSON]),
    junk=st.text(min_size=1, max_size=40).filter(
        lambda s: not _parses_as_json(s)
    ),
)
def test_json_model_malformed_or_empty_is_invalid(filename: str, junk: str) -> None:
    """Feature: engineering-video-generator, Property 15.

    Empty content and content that does not parse as JSON are invalid for every
    JSON_MODEL artifact (Req 10.3), regardless of which model the filename maps
    to.
    """
    with _tmp_dir() as d:
        path = d / filename

        # Missing -> invalid.
        assert is_valid(path, ArtifactKind.JSON_MODEL) is False

        # Empty -> invalid.
        path.write_text("", encoding="utf-8")
        assert is_valid(path, ArtifactKind.JSON_MODEL) is False

        # Non-JSON junk -> invalid.
        path.write_text(junk, encoding="utf-8")
        assert is_valid(path, ArtifactKind.JSON_MODEL) is False


def _parses_as_json(s: str) -> bool:
    """Whether ``s`` parses as JSON (used to constrain the malformed generator)."""
    try:
        json.loads(s)
    except json.JSONDecodeError:
        return False
    return True


# --------------------------------------------------------------------------- #
# Property 15 - MEDIA_VIDEO / MEDIA_AUDIO (ffprobe patched; no real subprocess)
# --------------------------------------------------------------------------- #


@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    kind=st.sampled_from([ArtifactKind.MEDIA_VIDEO, ArtifactKind.MEDIA_AUDIO]),
    probed_codec=st.sampled_from(["video", "audio", None]),
    returncode=st.sampled_from([0, 1]),
    nonempty=st.booleans(),
    present=st.booleans(),
    content=st.text(min_size=1, max_size=20),
)
def test_media_valid_iff_decodes_and_stream_matches(
    monkeypatch,
    kind: ArtifactKind,
    probed_codec: str | None,
    returncode: int,
    nonempty: bool,
    present: bool,
    content: str,
) -> None:
    """Feature: engineering-video-generator, Property 15.

    A MEDIA artifact is valid iff it exists, is non-empty, and the (faked)
    ffprobe decode succeeds reporting a stream whose codec type matches the
    requested kind (Req 10.3). Missing, empty, non-zero decode, and stream-type
    mismatch are all invalid.
    """
    want_stream = "video" if kind is ArtifactKind.MEDIA_VIDEO else "audio"
    _patch_ffprobe(monkeypatch, probed_codec, returncode=returncode)

    with _tmp_dir() as d:
        path = d / ("video_silent.mp4" if kind is ArtifactKind.MEDIA_VIDEO else "voiceover.wav")

        if present:
            path.write_text(content if nonempty else "", encoding="utf-8")

        # Reference rule for the exists-nonempty-decodes invariant.
        exists_nonempty = present and nonempty
        decode_ok = returncode == 0 and probed_codec == want_stream
        expected = exists_nonempty and decode_ok

        assert is_valid(path, kind) is expected


@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    kind=st.sampled_from([ArtifactKind.MEDIA_VIDEO, ArtifactKind.MEDIA_AUDIO]),
    content=st.text(min_size=1, max_size=20),
)
def test_media_invalid_when_ffprobe_unavailable(
    monkeypatch, kind: ArtifactKind, content: str
) -> None:
    """Feature: engineering-video-generator, Property 15.

    When ffprobe is not on PATH the media cannot be confirmed to decode, so a
    non-empty media artifact is still invalid (Req 10.3).
    """
    monkeypatch.setattr("vg.main.shutil.which", lambda name: None)

    def _no_run(args, **kwargs):  # pragma: no cover - must never be called
        raise AssertionError("subprocess.run must not run when ffprobe is unavailable")

    monkeypatch.setattr("vg.main.subprocess.run", _no_run)

    with _tmp_dir() as d:
        path = d / ("video_silent.mp4" if kind is ArtifactKind.MEDIA_VIDEO else "voiceover.wav")
        path.write_text(content, encoding="utf-8")
        assert is_valid(path, kind) is False


@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    kind=st.sampled_from([ArtifactKind.MEDIA_VIDEO, ArtifactKind.MEDIA_AUDIO]),
    content=st.text(min_size=1, max_size=20),
)
def test_media_invalid_when_ffprobe_times_out(
    monkeypatch, kind: ArtifactKind, content: str
) -> None:
    """Feature: engineering-video-generator, Property 15.

    A decode that does not complete (ffprobe timeout) means the media cannot be
    confirmed to parse, so the artifact is invalid (Req 10.3).
    """
    monkeypatch.setattr("vg.main.shutil.which", lambda name: "/usr/bin/ffprobe")

    def _timeout(args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args, timeout=60)

    monkeypatch.setattr("vg.main.subprocess.run", _timeout)

    with _tmp_dir() as d:
        path = d / ("video_silent.mp4" if kind is ArtifactKind.MEDIA_VIDEO else "voiceover.wav")
        path.write_text(content, encoding="utf-8")
        assert is_valid(path, kind) is False
