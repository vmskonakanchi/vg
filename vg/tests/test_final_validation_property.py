"""Property test for the final-validation success rule.

Feature: engineering-video-generator, Property 14
Property 14: Reported final success implies a playable file with both streams.
Validates: Requirements 9.2, 9.3

``validate_final(path, timeout_s=60)`` runs the ordered Requirement 9 checks
against the assembled ``final.mp4`` and returns a :class:`FinalValidation`. The
success rule under test is a strict biconditional (Req 9.2, 9.3):

    result.success is True
        IFF
    the file exists AND is > 0 bytes AND decodes AND has >= 1 video stream AND
    has >= 1 audio stream.

In particular, a REPORTED success IMPLIES a playable file with both streams:
whenever ``success`` is True the file is present with size > 0 and both stream
flags are True (Req 9.2). On any failure ``success`` is False with a non-empty
``detail`` naming the specific failing check, and the tool never reports success
(Req 9.3).

Seam choice -- why ``_probe_stream_types`` is patched directly:
``validate_final`` reaches ffprobe through the single internal seam
``vg.main._probe_stream_types(path, timeout_s)``, which returns a list of
``codec_type`` strings when the media decodes, or ``None`` when it cannot be read
at all (ffprobe missing / failed / timeout / unparseable). Monkeypatching that
one function is the cleanest, least brittle seam: it exercises exactly the
list-or-None contract ``validate_final`` consumes, without reconstructing
ffprobe JSON or `shutil.which` plumbing (those paths are covered by the unit
tests in ``test_final_validation.py``). No real ffprobe process is ever spawned.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import vg.main as main
from vg.main import validate_final

# Codec types ffprobe may report for a stream; "video"/"audio" drive the rule,
# "subtitle"/"data" are present-but-irrelevant distractors.
_CODEC_TYPES = st.sampled_from(["video", "audio", "subtitle", "data"])

# A probe result is either a (possibly empty) list of codec-type strings when the
# media decodes, or None simulating a file that cannot be decoded at all.
_PROBE_RESULT = st.one_of(
    st.none(),
    st.lists(_CODEC_TYPES, min_size=0, max_size=5),
)


def _write_final(root: Path, *, present: bool, size: int) -> Path:
    """Create ``final.mp4`` in ``root`` per the generated presence/size.

    When ``present`` is True the file is created with exactly ``size`` bytes
    (0 bytes when ``size`` is 0); when False the path is returned without being
    created so the exists check fails.
    """
    path = root / "final.mp4"
    if present:
        path.write_bytes(b"\x00" * size)
    return path


@settings(max_examples=200)
@given(
    file_present=st.booleans(),
    file_size=st.sampled_from([0, 1, 16, 1024]),
    probe_result=_PROBE_RESULT,
)
def test_final_success_iff_playable_with_both_streams(
    file_present: bool,
    file_size: int,
    probe_result: list[str] | None,
) -> None:
    """Feature: engineering-video-generator, Property 14.

    ``validate_final`` reports ``success=True`` IF AND ONLY IF the file exists,
    is > 0 bytes, decodes, and has >= 1 video stream AND >= 1 audio stream; a
    reported success implies a playable file with both streams (Req 9.2), and a
    failure never reports success and names the failing check (Req 9.3).
    """
    # Expected outcome derived straight from the Requirement 9 rule.
    decodes = probe_result is not None
    has_video = decodes and "video" in probe_result
    has_audio = decodes and "audio" in probe_result
    expected_success = (
        file_present and file_size > 0 and decodes and has_video and has_audio
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        path = _write_final(Path(tmp_dir), present=file_present, size=file_size)

        # Patch the single ffprobe seam so no real ffprobe runs; it returns the
        # generated list-or-None directly, exactly as validate_final consumes it.
        def _fake_probe(_path: Path, _timeout_s: int, _r=probe_result):
            return _r

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(main, "_probe_stream_types", _fake_probe)
        try:
            result = validate_final(path)
        finally:
            monkeypatch.undo()

        # The biconditional: success exactly matches the playable-with-both rule.
        assert result.success is expected_success

        if result.success:
            # Reported success IMPLIES a playable file with both streams
            # (Req 9.2): both stream flags set, and -- asserted while the temp
            # dir still exists -- the real file is present and non-empty.
            assert result.has_video_stream is True
            assert result.has_audio_stream is True
            assert result.detail is None
            assert path.is_file()
            assert path.stat().st_size > 0
        else:
            # Failure never reports success and names the failing check (Req 9.3).
            assert result.success is False
            assert isinstance(result.detail, str)
            assert result.detail.strip() != ""
