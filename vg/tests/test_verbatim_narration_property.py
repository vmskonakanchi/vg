"""Property test for verbatim narration submission to TTS.

Feature: engineering-video-generator, Property 11
Property 11: Narration is submitted to TTS verbatim.
Validates: Requirements 5.3

Requirement 5.3: the Voice_Module concatenates scene narration IN ORDER and
submits that text to the TTS provider VERBATIM -- character-for-character, with
no insertions, deletions, or substitutions of the narration content. The exact
concatenation (scene narrations joined by a single ``_SCENE_SEPARATOR``) IS the
text handed to ``provider.synthesize``.

The invariant exercised here, over an arbitrary ``Script`` whose scenes carry
arbitrary (including Unicode) narration:

    submitted_text == build_narration_text(script)
                   == _SCENE_SEPARATOR.join(scene.narration for scene in scenes)

Equality is EXACT -- the full Unicode codepoint sequence must match with no
normalization (no NFC/NFKC folding, no trimming, no case changes). We also
assert ``voice_report.narration_chars == len(submitted_text)`` so the recorded
character count tracks exactly what was synthesized.

A FAKE ``TTSProvider`` records the exact ``text`` it receives and returns canned
audio bytes, so no network call or real OpenAI client is ever constructed. The
audio-validation seam ``_measure_non_silent_seconds`` is monkeypatched to return
a passing value so the success path completes without ffmpeg. Each generated
example writes into its own temporary directory.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import SecretStr

from vg import generate_voice
from vg.generate_voice import build_narration_text, generate_voiceover
from vg.models import Config, Scene, Script, VoiceReport

# --------------------------------------------------------------------------- #
# Fake provider (no network, no OpenAI client)
# --------------------------------------------------------------------------- #


class _RecordingTTSProvider:
    """A TTSProvider double that records the exact text it is handed.

    Satisfies the vendor-neutral ``TTSProvider`` Protocol without touching the
    network or constructing the real OpenAI client. ``synthesize`` stores the
    verbatim ``text`` argument so the property can compare it against the
    expected concatenation, and returns canned non-empty audio bytes so the
    success path proceeds to audio validation.
    """

    def __init__(self) -> None:
        self.submitted: list[str] = []

    def synthesize(self, text: str, model: str, voice: str, timeout_s: int) -> bytes:
        self.submitted.append(text)
        return b"RIFFfake-wav-bytes"


def _config() -> Config:
    """Build a Config with all required TTS settings present.

    Passing ``_env_file=None`` avoids reading the ambient ``.env`` so the test
    is hermetic regardless of the developer's environment.
    """
    return Config(
        openrouter_api_key=SecretStr("test-key"),
        llm_model="some-model:online",
        tts_provider="elevenlabs",
        tts_model="eleven-tts",
        tts_voice="rachel",
        _env_file=None,
    )


# --------------------------------------------------------------------------- #
# Strategies
# --------------------------------------------------------------------------- #

# Narration text spanning a wide Unicode range: Latin, accented letters, CJK,
# emoji, combining marks, etc. ``max_codepoint`` reaches well past the BMP so
# astral-plane characters (emoji) are exercised too. We keep each narration
# non-empty via ``min_size=1``.
_NARRATION_TEXT = st.text(
    alphabet=st.characters(min_codepoint=1, max_codepoint=0x10FFFF),
    min_size=1,
    max_size=60,
)

# Identifier-ish fields that still allow arbitrary text; narrow enough to keep
# the Scene valid while not constraining the narration under test.
_SHORT_TEXT = st.text(min_size=1, max_size=20)
_SOURCE_ID = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=1, max_size=10
)


@st.composite
def _scene(draw: st.DrawFn, narration: str, index: int) -> Scene:
    """A valid Scene with the given (arbitrary, possibly Unicode) narration."""
    return Scene(
        scene_id=f"sc{index}",
        title=draw(_SHORT_TEXT),
        narration=narration,
        visual_description=draw(_SHORT_TEXT),
        technical_claims=draw(st.lists(_SHORT_TEXT, min_size=1, max_size=3)),
        source_ids=draw(st.lists(_SOURCE_ID, min_size=1, max_size=3)),
    )


@st.composite
def _script(draw: st.DrawFn) -> Script:
    """A Script with >= 1 scene whose combined narration is non-empty.

    The property is about verbatim submission, so we must reach the synthesis
    path -- i.e. ``build_narration_text(script).strip() != ""`` -- otherwise the
    module would abort as ``missing_narration``. We force at least one scene to
    carry non-whitespace narration while leaving the remaining scenes'
    narration fully arbitrary (including whitespace-only and Unicode).
    """
    narrations = draw(st.lists(_NARRATION_TEXT, min_size=1, max_size=6))
    # Guarantee the overall narration is non-whitespace by injecting a scene
    # with a non-whitespace narration at an arbitrary position. This never
    # alters the verbatim property -- it just keeps us on the synthesis path.
    anchor = draw(_NARRATION_TEXT.filter(lambda s: s.strip() != ""))
    insert_at = draw(st.integers(min_value=0, max_value=len(narrations)))
    narrations.insert(insert_at, anchor)

    scenes = [draw(_scene(n, i)) for i, n in enumerate(narrations)]
    return Script(scenes=scenes)


# --------------------------------------------------------------------------- #
# Property 11
# --------------------------------------------------------------------------- #


# ``function_scoped_fixture`` is suppressed because we deliberately create a
# fresh per-example temp dir inside the test body (not via tmp_path) so each
# generated example writes into its own clean directory.
@settings(
    max_examples=200,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(script=_script())
def test_narration_is_submitted_to_tts_verbatim(script: Script, monkeypatch) -> None:
    """Feature: engineering-video-generator, Property 11.

    For an arbitrary Script (including Unicode narration), the text handed to
    ``provider.synthesize`` equals ``build_narration_text(script)`` EXACTLY --
    character-for-character with no insertions, deletions, or substitutions --
    which is the in-order concatenation of scene narrations joined by the
    scene separator (Req 5.3). The recorded ``narration_chars`` equals the
    length of that exact text.
    """
    # No ffmpeg: force the audio-validation seam onto the success path and stub
    # the mp3->wav transcode seam to a pass-through so the fake bytes are not
    # decoded by a real ffmpeg.
    monkeypatch.setattr(generate_voice, "_measure_non_silent_seconds", lambda p: 1.5)
    monkeypatch.setattr(generate_voice, "_mp3_to_wav_bytes", lambda b: b)

    provider = _RecordingTTSProvider()

    # The expected verbatim text, computed two independent ways.
    expected = build_narration_text(script)
    manual_join = generate_voice._SCENE_SEPARATOR.join(
        scene.narration for scene in script.scenes
    )
    assert expected == manual_join

    with tempfile.TemporaryDirectory() as tmp:
        output_dir = Path(tmp)
        generate_voiceover(script, output_dir, provider, _config())
        report_text = (output_dir / "voice_report.json").read_text(encoding="utf-8")

    # Exactly one synthesize call reached the provider.
    assert len(provider.submitted) == 1
    submitted = provider.submitted[0]

    # Core invariant (Req 5.3): the submitted text is the exact concatenation,
    # character-for-character. Comparing the full strings catches any insertion,
    # deletion, or substitution; comparing codepoint tuples additionally rejects
    # any silent Unicode normalization.
    assert submitted == expected
    assert submitted == manual_join
    assert tuple(submitted) == tuple(expected)
    assert [ord(ch) for ch in submitted] == [ord(ch) for ch in expected]

    # The recorded character count tracks exactly what was synthesized.
    report = VoiceReport.model_validate(json.loads(report_text))
    assert report.narration_chars == len(submitted)
