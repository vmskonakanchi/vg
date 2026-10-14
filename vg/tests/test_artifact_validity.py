"""Unit tests for artifact validity and resume reuse (Req 10.3, 10.4, 10.5, 10.6).

Covers:
- is_valid across valid / missing / empty / malformed-JSON / schema-invalid
  artifacts, and text / python / media kinds.
- check_upstream / require_upstream resume behavior: reuse of valid artifacts,
  stopping at (and naming) the first missing/invalid upstream, and preservation
  of existing files on failure.

Media (ffprobe) checks are driven through a patched subprocess so the suite
makes no real decode subprocess calls.
"""
import json
from pathlib import Path

import pytest

from vg.main import (
    ArtifactKind,
    ResumeError,
    artifact_is_valid,
    check_upstream,
    is_valid,
    require_upstream,
    resolve_job_paths,
)

# --------------------------------------------------------------------------- #
# Fixtures: a job directory on tmp_path plus small valid artifact payloads
# --------------------------------------------------------------------------- #

# A minimal valid sources.json payload (list[Source]).
_VALID_SOURCES = [
    {
        "id": "s1",
        "url": "https://example.com/doc",
        "title": "Example Doc",
        "claims_supported": ["claim-a"],
    }
]

# A minimal valid script.json payload (Script with >=1 scene, >=1 source_id).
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

# A minimal valid render_report.json payload (RenderReport).
_VALID_RENDER_REPORT = {
    "success": True,
    "attempts": 1,
    "checks": [
        {"name": "resolution", "passed": True, "expected": "1920x1080", "measured": "1920x1080"}
    ],
    "failed_phase": None,
    "error_detail": None,
}

# A minimal valid voice_report.json payload (VoiceReport).
_VALID_VOICE_REPORT = {
    "success": True,
    "failure_kind": None,
    "detail": None,
    "audio_path": "voiceover.wav",
    "non_silent_seconds": 1.5,
    "narration_chars": 12,
}


@pytest.fixture
def job(tmp_path: Path):
    paths = resolve_job_paths("20250514T101233Z-example", tmp_path)
    paths.root.mkdir(parents=True, exist_ok=True)
    return paths


def _write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


# --------------------------------------------------------------------------- #
# is_valid: text and python kinds
# --------------------------------------------------------------------------- #


def test_text_valid_when_nonempty(job):
    _write(job.research_md, "# Research\nsome prose")
    assert is_valid(job.research_md, ArtifactKind.TEXT) is True


def test_text_invalid_when_missing(job):
    assert is_valid(job.research_md, ArtifactKind.TEXT) is False


def test_text_invalid_when_empty(job):
    _write(job.research_md, "")
    assert is_valid(job.research_md, ArtifactKind.TEXT) is False


def test_python_valid_when_parseable(job):
    _write(job.animation_py, "from manim import Scene\n\n\nclass S(Scene):\n    pass\n")
    assert is_valid(job.animation_py, ArtifactKind.PYTHON) is True


def test_python_invalid_when_syntax_error(job):
    _write(job.animation_py, "def broken(:\n    pass\n")
    assert is_valid(job.animation_py, ArtifactKind.PYTHON) is False


def test_python_invalid_when_empty(job):
    _write(job.animation_py, "")
    assert is_valid(job.animation_py, ArtifactKind.PYTHON) is False


# --------------------------------------------------------------------------- #
# is_valid: JSON-with-model kinds
# --------------------------------------------------------------------------- #


def test_sources_json_valid(job):
    _write(job.sources_json, json.dumps(_VALID_SOURCES))
    assert is_valid(job.sources_json, ArtifactKind.JSON_MODEL) is True


def test_script_json_valid(job):
    _write(job.script_json, json.dumps(_VALID_SCRIPT))
    assert is_valid(job.script_json, ArtifactKind.JSON_MODEL) is True


def test_render_report_valid(job):
    _write(job.render_report, json.dumps(_VALID_RENDER_REPORT))
    assert is_valid(job.render_report, ArtifactKind.JSON_MODEL) is True


def test_voice_report_valid(job):
    _write(job.voice_report, json.dumps(_VALID_VOICE_REPORT))
    assert is_valid(job.voice_report, ArtifactKind.JSON_MODEL) is True


def test_json_invalid_when_missing(job):
    assert is_valid(job.sources_json, ArtifactKind.JSON_MODEL) is False


def test_json_invalid_when_empty(job):
    _write(job.sources_json, "")
    assert is_valid(job.sources_json, ArtifactKind.JSON_MODEL) is False


def test_json_invalid_when_malformed(job):
    _write(job.sources_json, "{not: valid json,,,}")
    assert is_valid(job.sources_json, ArtifactKind.JSON_MODEL) is False


def test_json_invalid_when_schema_invalid(job):
    # Parses as JSON but violates the Script schema (empty scenes list).
    _write(job.script_json, json.dumps({"scenes": []}))
    assert is_valid(job.script_json, ArtifactKind.JSON_MODEL) is False


def test_json_invalid_when_wrong_shape(job):
    # sources.json must be a list[Source]; an object is the wrong shape.
    _write(job.sources_json, json.dumps({"id": "s1"}))
    assert is_valid(job.sources_json, ArtifactKind.JSON_MODEL) is False


# --------------------------------------------------------------------------- #
# is_valid: media kinds (ffprobe patched; no real subprocess decode)
# --------------------------------------------------------------------------- #


def _fake_ffprobe_run(codec_type: str, returncode: int = 0):
    """Build a subprocess.run stand-in returning a fixed ffprobe JSON payload."""

    class _Completed:
        def __init__(self):
            self.returncode = returncode
            self.stdout = json.dumps({"streams": [{"codec_type": codec_type}]})
            self.stderr = ""

    def _run(args, **kwargs):
        assert isinstance(args, list), "ffprobe must be invoked with an argument list"
        return _Completed()

    return _run


def test_media_video_valid_when_ffprobe_decodes_video(job, monkeypatch):
    monkeypatch.setattr("vg.main.shutil.which", lambda name: "/usr/bin/ffprobe")
    monkeypatch.setattr("vg.main.subprocess.run", _fake_ffprobe_run("video"))
    _write(job.video_silent, "not-real-mp4-bytes")  # non-empty; decode is faked
    assert is_valid(job.video_silent, ArtifactKind.MEDIA_VIDEO) is True


def test_media_audio_valid_when_ffprobe_decodes_audio(job, monkeypatch):
    monkeypatch.setattr("vg.main.shutil.which", lambda name: "/usr/bin/ffprobe")
    monkeypatch.setattr("vg.main.subprocess.run", _fake_ffprobe_run("audio"))
    _write(job.voiceover_wav, "not-real-wav-bytes")
    assert is_valid(job.voiceover_wav, ArtifactKind.MEDIA_AUDIO) is True


def test_media_invalid_when_stream_type_mismatch(job, monkeypatch):
    # ffprobe reports only an audio stream but we asked for video.
    monkeypatch.setattr("vg.main.shutil.which", lambda name: "/usr/bin/ffprobe")
    monkeypatch.setattr("vg.main.subprocess.run", _fake_ffprobe_run("audio"))
    _write(job.video_silent, "bytes")
    assert is_valid(job.video_silent, ArtifactKind.MEDIA_VIDEO) is False


def test_media_invalid_when_ffprobe_nonzero(job, monkeypatch):
    monkeypatch.setattr("vg.main.shutil.which", lambda name: "/usr/bin/ffprobe")
    monkeypatch.setattr("vg.main.subprocess.run", _fake_ffprobe_run("video", returncode=1))
    _write(job.video_silent, "bytes")
    assert is_valid(job.video_silent, ArtifactKind.MEDIA_VIDEO) is False


def test_media_invalid_when_missing(job, monkeypatch):
    monkeypatch.setattr("vg.main.shutil.which", lambda name: "/usr/bin/ffprobe")
    # Should short-circuit on missing file before touching subprocess.
    assert is_valid(job.video_silent, ArtifactKind.MEDIA_VIDEO) is False


def test_media_invalid_when_empty(job, monkeypatch):
    monkeypatch.setattr("vg.main.shutil.which", lambda name: "/usr/bin/ffprobe")
    _write(job.video_silent, "")
    assert is_valid(job.video_silent, ArtifactKind.MEDIA_VIDEO) is False


def test_media_invalid_when_ffprobe_unavailable(job, monkeypatch):
    # ffprobe not on PATH: media cannot be confirmed to decode -> invalid.
    monkeypatch.setattr("vg.main.shutil.which", lambda name: None)
    _write(job.video_silent, "bytes")
    assert is_valid(job.video_silent, ArtifactKind.MEDIA_VIDEO) is False


def test_media_invalid_when_ffprobe_times_out(job, monkeypatch):
    import subprocess

    monkeypatch.setattr("vg.main.shutil.which", lambda name: "/usr/bin/ffprobe")

    def _timeout(args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args, timeout=60)

    monkeypatch.setattr("vg.main.subprocess.run", _timeout)
    _write(job.video_silent, "bytes")
    assert is_valid(job.video_silent, ArtifactKind.MEDIA_VIDEO) is False


# --------------------------------------------------------------------------- #
# artifact_is_valid: resolves kind by field name
# --------------------------------------------------------------------------- #


def test_artifact_is_valid_resolves_kind(job):
    _write(job.research_md, "prose")
    assert artifact_is_valid(job, "research_md") is True


def test_artifact_is_valid_rejects_unknown_field(job):
    with pytest.raises(ValueError):
        artifact_is_valid(job, "not_a_field")


# --------------------------------------------------------------------------- #
# check_upstream / require_upstream: resume reuse and stop-on-first-invalid
# --------------------------------------------------------------------------- #

# Research-stage upstream artifacts in pipeline order (what `render` resumes on).
_RESEARCH_UPSTREAM = ["research_md", "sources_json", "script_json"]


def _write_valid_research(job) -> None:
    _write(job.research_md, "# Research\nprose")
    _write(job.sources_json, json.dumps(_VALID_SOURCES))
    _write(job.script_json, json.dumps(_VALID_SCRIPT))


def test_check_upstream_all_valid_reuses_all(job):
    _write_valid_research(job)
    result = check_upstream(job, _RESEARCH_UPSTREAM)
    assert result.ok is True
    assert result.reused == _RESEARCH_UPSTREAM
    assert result.failed_field is None


def test_check_upstream_stops_at_first_missing(job):
    # research.md present and valid, sources.json missing -> stop at sources_json.
    _write(job.research_md, "prose")
    result = check_upstream(job, _RESEARCH_UPSTREAM)
    assert result.ok is False
    assert result.reused == ["research_md"]
    assert result.failed_field == "sources_json"
    assert result.failed_path == job.sources_json
    assert result.reason == "missing"


def test_check_upstream_stops_at_first_invalid(job):
    # research.md + sources.json valid, script.json malformed -> stop at script_json.
    _write(job.research_md, "prose")
    _write(job.sources_json, json.dumps(_VALID_SOURCES))
    _write(job.script_json, "{malformed")
    result = check_upstream(job, _RESEARCH_UPSTREAM)
    assert result.ok is False
    assert result.reused == ["research_md", "sources_json"]
    assert result.failed_field == "script_json"
    assert result.reason == "invalid"


def test_check_upstream_reports_first_failure_only(job):
    # Nothing written: must name the FIRST upstream artifact, not a later one.
    result = check_upstream(job, _RESEARCH_UPSTREAM)
    assert result.ok is False
    assert result.reused == []
    assert result.failed_field == "research_md"
    assert result.reason == "missing"


def test_check_upstream_preserves_existing_files_on_failure(job):
    # A failing resume check must not delete or modify existing artifacts.
    _write(job.research_md, "prose")
    _write(job.sources_json, json.dumps(_VALID_SOURCES))
    # script.json intentionally absent -> failure expected.
    before = {
        job.research_md: job.research_md.read_text(encoding="utf-8"),
        job.sources_json: job.sources_json.read_text(encoding="utf-8"),
    }
    result = check_upstream(job, _RESEARCH_UPSTREAM)
    assert result.ok is False
    # Existing files unchanged.
    for path, content in before.items():
        assert path.is_file()
        assert path.read_text(encoding="utf-8") == content


def test_require_upstream_returns_reused_when_all_valid(job):
    _write_valid_research(job)
    reused = require_upstream(job, _RESEARCH_UPSTREAM)
    assert reused == _RESEARCH_UPSTREAM


def test_require_upstream_raises_naming_first_invalid(job):
    _write(job.research_md, "prose")
    _write(job.sources_json, json.dumps(_VALID_SOURCES))
    _write(job.script_json, "{malformed")
    with pytest.raises(ResumeError) as excinfo:
        require_upstream(job, _RESEARCH_UPSTREAM)
    err = excinfo.value
    assert err.field == "script_json"
    assert err.path == job.script_json
    assert err.reason == "invalid"
    assert "script_json" in str(err)
    assert "preserved" in str(err)
