"""Unit tests for `generate_animation_code` (task 7.2).

Tag: Feature: engineering-video-generator, Task 7.2
Validates: Requirements 2.1, 2.4, 2.5, 2.6

These tests use a FAKE code-generation seam that returns canned Manim source
with NO network and NO real client construction (Req 13.4). They cover:

- A successful generation writes `animation.py` with the returned source and
  returns its ABSOLUTE path (Req 2.1, 2.5).
- The prompt is grounded strictly in the approved research (research_md +
  per-scene technical_claims/visual_description) so no new technical claims
  can be introduced (Req 2.1, 2.6).
- A missing or non-writable `output_dir` aborts WITHOUT writing a partial
  `animation.py` (Req 2.4).
- A Manim version mismatch aborts before any write (Req 2.3 via the existing
  version gate) - no `animation.py` is produced.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from vg import render_video
from vg.models import ResearchResult, Scene, Script, Source
from vg.render_video import (
    AnimationCodegenError,
    EXPECTED_MANIM_VERSION,
    ManimVersionError,
    build_codegen_prompt,
    generate_animation_code,
    introspect_manim_api,
)

# Canned Manim source the FAKE generator returns; it uses only symbols that
# exist in the installed Manim and is syntactically valid Python.
_CANNED_SOURCE = (
    "from manim import Scene, Text\n\n\n"
    "class Explainer(Scene):\n"
    "    def construct(self):\n"
    "        self.add(Text('TCP'))\n"
)


def _research() -> ResearchResult:
    """A minimal, fully-valid approved ResearchResult for codegen."""
    source = Source(
        id="s1",
        url="https://www.rfc-editor.org/rfc/rfc9293",
        title="RFC 9293",
        claims_supported=["TCP provides reliable, ordered delivery"],
    )
    scene = Scene(
        scene_id="sc1",
        title="Reliable delivery",
        narration="TCP guarantees reliable, ordered delivery of bytes.",
        visual_description="Packets flowing in order along a pipe.",
        technical_claims=["TCP provides reliable, ordered delivery"],
        source_ids=["s1"],
    )
    return ResearchResult(
        research_md="# TCP\n\nTCP provides reliable, ordered delivery of a byte stream.",
        sources=[source],
        script=Script(scenes=[scene]),
    )


class _FakeConfig:
    """Minimal stand-in for Config; only api_timeout_s is touched by codegen."""

    api_timeout_s = 60


class _RecordingGenerator:
    """FAKE CodeGenerator: records the prompt and returns canned source.

    No network, no client - this is the seam that makes codegen offline-testable.
    """

    def __init__(self, source: str = _CANNED_SOURCE) -> None:
        self.source = source
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.source


def test_writes_animation_py_and_returns_absolute_path(tmp_path: Path) -> None:
    """A successful generation writes the returned source and returns an absolute path (Req 2.1, 2.5)."""
    gen = _RecordingGenerator()

    path = generate_animation_code(
        _research(), tmp_path, provider=object(), config=_FakeConfig(), generate=gen
    )

    assert path.is_absolute()
    assert path == (tmp_path / "animation.py").resolve()
    assert path.is_file()
    assert path.read_text(encoding="utf-8") == _CANNED_SOURCE
    # The seam was invoked exactly once with a non-empty prompt.
    assert len(gen.prompts) == 1
    assert gen.prompts[0].strip()


def test_prompt_is_grounded_only_in_approved_research(tmp_path: Path) -> None:
    """The prompt embeds the approved research + storyboard and the API surface (Req 2.1, 2.2, 2.6)."""
    research = _research()
    api = introspect_manim_api()
    prompt = build_codegen_prompt(research, api)

    # Approved research prose and each scene's approved material appear verbatim.
    assert research.research_md in prompt
    scene = research.script.scenes[0]
    assert scene.visual_description in prompt
    assert scene.technical_claims[0] in prompt
    # The installed API surface is embedded for grounding (Req 2.2).
    assert "Scene" in prompt
    # The "no new technical claims" constraint is stated in-band (Req 2.6).
    assert "Req 2.1, 2.6" in prompt or "not already present" in prompt


def test_prompt_forbids_on_screen_sources_and_sets_pacing_budget(tmp_path: Path) -> None:
    """The prompt bans on-screen citations/sources and sets a per-scene time budget."""
    research = _research()
    prompt = build_codegen_prompt(research, introspect_manim_api())

    # No-sources rule: the video must not render citations/URLs/references.
    lowered = prompt.lower()
    assert "do not render citations" in lowered
    assert "url" in lowered  # URLs explicitly forbidden on screen

    # Pacing: a per-scene target on-screen duration is present so the animation
    # length tracks the narration. The sample narration is 7 words -> the 3s
    # floor applies.
    assert "Target on-screen duration" in prompt
    assert "~3s" in prompt


def test_missing_output_dir_aborts_without_writing(tmp_path: Path) -> None:
    """A non-existent output_dir aborts and writes no animation.py (Req 2.4)."""
    missing = tmp_path / "does-not-exist"
    gen = _RecordingGenerator()

    with pytest.raises(AnimationCodegenError):
        generate_animation_code(
            _research(), missing, provider=object(), config=_FakeConfig(), generate=gen
        )

    # No directory was created and nothing was written.
    assert not missing.exists()
    assert not (missing / "animation.py").exists()


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="POSIX permission bits required; root bypasses them",
)
def test_non_writable_output_dir_aborts_without_writing(tmp_path: Path) -> None:
    """A read-only output_dir aborts and writes no partial animation.py (Req 2.4)."""
    readonly = tmp_path / "readonly"
    readonly.mkdir()
    # Strip write permission so os.access(..., W_OK) fails.
    readonly.chmod(0o500)
    gen = _RecordingGenerator()

    try:
        with pytest.raises(AnimationCodegenError):
            generate_animation_code(
                _research(), readonly, provider=object(), config=_FakeConfig(), generate=gen
            )
        assert not (readonly / "animation.py").exists()
    finally:
        # Restore permissions so tmp_path cleanup can remove the directory.
        readonly.chmod(0o700)


def test_version_mismatch_aborts_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Manim version mismatch aborts before any write (Req 2.3) - no animation.py."""
    monkeypatch.setattr(render_video, "_installed_manim_version", lambda: "0.21.0")
    gen = _RecordingGenerator()

    with pytest.raises(ManimVersionError) as excinfo:
        generate_animation_code(
            _research(), tmp_path, provider=object(), config=_FakeConfig(), generate=gen
        )

    assert excinfo.value.detected == "0.21.0"
    assert excinfo.value.expected == EXPECTED_MANIM_VERSION
    # Aborted before generation and before any write.
    assert gen.prompts == []
    assert not (tmp_path / "animation.py").exists()


def test_empty_generation_result_aborts_without_writing(tmp_path: Path) -> None:
    """An empty generation result aborts rather than writing an empty file (Req 2.5)."""
    gen = _RecordingGenerator(source="   \n  ")

    with pytest.raises(AnimationCodegenError):
        generate_animation_code(
            _research(), tmp_path, provider=object(), config=_FakeConfig(), generate=gen
        )

    assert not (tmp_path / "animation.py").exists()
