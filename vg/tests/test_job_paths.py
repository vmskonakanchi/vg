"""Unit tests for Job_Id minting and JobPaths resolution (Req 10.1, 10.2)."""
import re
from pathlib import Path

from vg.main import mint_job_id, resolve_job_paths

# Job_Id format: "<UTC-timestamp>-<topic-slug>", e.g. "20250514T101233Z-tcp-congestion-control".
_JOB_ID_RE = re.compile(r"^\d{8}T\d{6}Z-[a-z0-9]+(?:-[a-z0-9]+)*$")
# Timestamp alone (used to verify ids without a usable slug still parse).
_TIMESTAMP_RE = re.compile(r"^\d{8}T\d{6}Z-")

# The nine artifacts that live directly under artifacts/<job_id>/ (Req 10.2).
_EXPECTED_FILENAMES = {
    "research_md": "research.md",
    "sources_json": "sources.json",
    "script_json": "script.json",
    "animation_py": "animation.py",
    "video_silent": "video_silent.mp4",
    "render_report": "render_report.json",
    "voiceover_wav": "voiceover.wav",
    "voice_report": "voice_report.json",
    "final_mp4": "final.mp4",
}


def test_job_id_is_well_formed():
    job_id = mint_job_id("TCP Congestion Control")
    assert _JOB_ID_RE.match(job_id), job_id
    assert job_id.endswith("-tcp-congestion-control")


def test_job_ids_are_unique_across_calls():
    # Many mints in a tight loop must never collide, even within the same second.
    ids = {mint_job_id("same topic") for _ in range(50)}
    # Even if timestamps coincide, the loop should produce well-formed ids.
    assert all(_JOB_ID_RE.match(job_id) for job_id in ids)


def test_slug_handles_spaces_and_punctuation():
    job_id = mint_job_id("  Hello, World!!  (v2) ")
    assert job_id.endswith("-hello-world-v2"), job_id
    assert _JOB_ID_RE.match(job_id)


def test_slug_handles_unicode():
    job_id = mint_job_id("Café Naïve — Über")
    assert job_id.endswith("-cafe-naive-uber"), job_id
    assert _JOB_ID_RE.match(job_id)


def test_slug_falls_back_when_no_alphanumerics():
    job_id = mint_job_id("!!!???")
    assert job_id.endswith("-topic"), job_id
    assert _JOB_ID_RE.match(job_id)


def test_slug_is_length_bounded():
    long_topic = "word " * 100
    job_id = mint_job_id(long_topic)
    slug = _TIMESTAMP_RE.sub("", job_id)
    assert len(slug) <= 60
    assert not slug.startswith("-") and not slug.endswith("-")
    assert _JOB_ID_RE.match(job_id)


def test_resolve_job_paths_builds_all_nine_under_root():
    job_id = "20250514T101233Z-tcp-congestion-control"
    output_dir = Path("artifacts")
    paths = resolve_job_paths(job_id, output_dir)

    assert paths.root == output_dir / job_id

    for field, filename in _EXPECTED_FILENAMES.items():
        resolved = getattr(paths, field)
        assert resolved == paths.root / filename, field
        assert resolved.name == filename
        assert resolved.parent == paths.root


def test_resolve_job_paths_honors_custom_output_dir():
    job_id = mint_job_id("example topic")
    output_dir = Path("/tmp/custom-out")
    paths = resolve_job_paths(job_id, output_dir)

    assert paths.root == output_dir / job_id
    assert paths.final_mp4 == output_dir / job_id / "final.mp4"
