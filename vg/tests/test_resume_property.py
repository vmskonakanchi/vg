"""Property 16: Resume reuses valid artifacts and stops on the first invalid upstream.

Tag: Feature: engineering-video-generator, Property 16
Validates: Requirements 10.5, 10.6

For any combination of upstream-artifact validity states, iterating the required
upstream artifacts IN pipeline order, `check_upstream` reuses exactly the maximal
leading run of valid artifacts and stops at the FIRST missing/invalid one, naming
it with the correct reason ("missing" vs "invalid"); when every upstream artifact
is valid it reuses all of them. The check is read-only: existing files are never
modified or deleted (Req 10.6). `require_upstream` raises `ResumeError` naming the
first failure, or returns the reused list when all are valid.

This test is hermetic: it covers only text / JSON upstream artifacts (no media),
so no ffprobe subprocess ever runs. Each example builds its own job directory
inside a tmp dir created in the test body (no function-scoped pytest fixtures),
which keeps Hypothesis happy without tripping the function-scoped-fixture health
check.
"""
import json
import tempfile
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from vg.main import (
    ResumeError,
    check_upstream,
    resolve_job_paths,
)

# --------------------------------------------------------------------------- #
# Known-good payloads for the research-stage upstream artifacts
# --------------------------------------------------------------------------- #

# research.md is TEXT: any non-empty UTF-8 text is valid.
_VALID_RESEARCH_MD = "# Research\nSome valid prose about an engineering topic.\n"

# sources.json is JSON_MODEL (list[Source]): a minimal valid single-source list.
_VALID_SOURCES = [
    {
        "id": "s1",
        "url": "https://example.com/doc",
        "title": "Example Doc",
        "claims_supported": ["claim-a"],
    }
]

# script.json is JSON_MODEL (Script): one scene referencing the source above.
_VALID_SCRIPT = {
    "scenes": [
        {
            "scene_id": "sc1",
            "title": "Intro",
            "narration": "Hello world.",
            "visual_description": "A title card.",
            "technical_claims": ["claim-a"],
            "source_ids": ["s1"],
        }
    ]
}

# Research-stage upstream artifacts in pipeline order (what `render` resumes on).
_RESEARCH_UPSTREAM = ["research_md", "sources_json", "script_json"]

# A valid payload (as a serialized string) per upstream field.
_VALID_PAYLOAD: dict[str, str] = {
    "research_md": _VALID_RESEARCH_MD,
    "sources_json": json.dumps(_VALID_SOURCES),
    "script_json": json.dumps(_VALID_SCRIPT),
}

# A malformed-but-present payload per upstream field. These exist and are
# non-empty but fail the field's declared-format validity rule:
# - research.md is TEXT, which is valid whenever non-empty, so the only way to
#   make it present-and-invalid is an empty file (size 0 -> invalid).
# - the JSON fields get malformed JSON that cannot parse / validate.
_INVALID_PAYLOAD: dict[str, str] = {
    "research_md": "",                 # present (created) but empty -> invalid TEXT
    "sources_json": "{not valid json,,,}",
    "script_json": '{"scenes": []}',   # parses as JSON but violates the Script schema
}

# The three validity states each upstream artifact can take in an example.
VALID = "valid"
MISSING = "missing"
INVALID = "invalid"
_STATES = (VALID, MISSING, INVALID)


def _states_strategy() -> st.SearchStrategy[dict[str, str]]:
    """Draw an independent validity state for each upstream field."""
    return st.fixed_dictionaries(
        {field: st.sampled_from(_STATES) for field in _RESEARCH_UPSTREAM}
    )


def _materialize(job, states: dict[str, str]) -> None:
    """Write artifacts onto ``job`` according to ``states``.

    - VALID   -> write the known-good payload.
    - INVALID -> write the malformed payload (present but fails validity;
                 for TEXT this is an empty file, which `is_valid` rejects).
    - MISSING -> write nothing (the file simply does not exist).
    """
    for field in _RESEARCH_UPSTREAM:
        state = states[field]
        path: Path = getattr(job, field)
        if state == VALID:
            path.write_text(_VALID_PAYLOAD[field], encoding="utf-8")
        elif state == INVALID:
            path.write_text(_INVALID_PAYLOAD[field], encoding="utf-8")
        # MISSING: leave the path absent.


def _expected(states: dict[str, str]) -> tuple[list[str], str | None, str | None]:
    """Compute the expected (reused-prefix, first-failure-field, reason).

    Walks the upstream list in order: every leading VALID field is reused; the
    first non-VALID field is the failure (reason mirrors its state). If all are
    VALID, there is no failure.
    """
    reused: list[str] = []
    for field in _RESEARCH_UPSTREAM:
        if states[field] == VALID:
            reused.append(field)
            continue
        # First non-valid field: reason is exactly its state (missing/invalid).
        return reused, field, states[field]
    return reused, None, None


def _snapshot(job, states: dict[str, str]) -> dict[Path, bytes]:
    """Snapshot the on-disk bytes of every present artifact before the call."""
    snap: dict[Path, bytes] = {}
    for field in _RESEARCH_UPSTREAM:
        path: Path = getattr(job, field)
        if path.is_file():
            snap[path] = path.read_bytes()
    return snap


@settings(max_examples=200, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(states=_states_strategy())
def test_resume_reuses_valid_prefix_and_stops_on_first_invalid(states: dict[str, str]) -> None:
    """check_upstream/require_upstream reuse the valid prefix, stop at the first
    non-valid upstream artifact, name it with the right reason, and never touch
    existing files (Req 10.5, 10.6)."""
    # A fresh temp directory per example keeps every run fully isolated and
    # avoids function-scoped pytest fixtures under Hypothesis.
    with tempfile.TemporaryDirectory() as tmp:
        output_dir = Path(tmp)
        job = resolve_job_paths("20250514T101233Z-example", output_dir)
        job.root.mkdir(parents=True, exist_ok=True)
        _materialize(job, states)

        expected_reused, expected_failed, expected_reason = _expected(states)
        before = _snapshot(job, states)

        result = check_upstream(job, _RESEARCH_UPSTREAM)

        # Reused prefix is exactly the maximal leading run of valid artifacts.
        assert result.reused == expected_reused

        if expected_failed is None:
            # Everything valid: ok, reused == required, no failure recorded.
            assert result.ok is True
            assert result.reused == _RESEARCH_UPSTREAM
            assert result.failed_field is None
            assert result.failed_path is None
            assert result.reason is None
        else:
            # Stopped at the FIRST non-valid artifact, naming it + the reason.
            assert result.ok is False
            assert result.failed_field == expected_failed
            assert result.failed_path == getattr(job, expected_failed)
            assert result.reason == expected_reason

        # Read-only guarantee: no existing file was modified or deleted, and no
        # previously-absent file was created (Req 10.6).
        after = _snapshot(job, states)
        assert after == before

        # require_upstream mirrors check_upstream: returns the reused list when
        # all valid, else raises ResumeError naming the first failure.
        if expected_failed is None:
            assert check_upstream(job, _RESEARCH_UPSTREAM).ok is True
            reused = _require_and_capture(job)
            assert reused == _RESEARCH_UPSTREAM
        else:
            try:
                _require_and_capture(job)
            except ResumeError as err:
                assert err.field == expected_failed
                assert err.path == getattr(job, expected_failed)
                assert err.reason == expected_reason
                assert expected_failed in str(err)
                assert "preserved" in str(err)
            else:
                raise AssertionError(
                    f"require_upstream should have raised for states={states}"
                )

        # The require_upstream call must also leave files untouched.
        assert _snapshot(job, states) == before


def _require_and_capture(job) -> list[str]:
    """Call require_upstream for the research upstream list."""
    from vg.main import require_upstream

    return require_upstream(job, _RESEARCH_UPSTREAM)
