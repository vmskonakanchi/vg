"""End-to-end render integration test (Req 13.6).

This is the ONE and ONLY test in the suite that exercises the REAL Manim render
and the REAL ffprobe media validation — every other test injects fakes so the
unit suite spawns no Manim/ffprobe and makes no paid calls (Req 13.4, 13.5).

Per Req 13.6 the suite must include at least one integration test that renders a
known-good local animation example, completes within 300 s, and asserts a
non-corrupt output file. This test does exactly that:

* It renders the checked-in offline fixture ``data/known_good_scene.py`` (a tiny
  real Manim 0.22.0 scene) through the REAL restricted-subprocess sandbox
  (:func:`vg.render_video.run_render_sandbox`) at low quality (``-ql``), with the
  300 s sandbox timeout.
* It validates the produced mp4 with the REAL ffprobe seam
  (:func:`vg.render_video._probe_media`, via
  :func:`vg.render_video.validate_silent_video`), asserting the output EXISTS,
  is non-empty, and DECODES as video (a non-corrupt file). Exact
  resolution/fps/duration are intentionally relaxed — the requirement's point is
  a decodable, non-corrupt output, not pixel-exact dimensions at ``-ql``.

Skips (never fails) when FFmpeg is not on PATH or Manim is not importable at the
expected version, with a clear reason. It constructs NO OpenAI client, so the
session autouse guard (conftest) is satisfied with no opt-out needed.

Output location: ``build_render_command`` runs
``python -m manim render -ql animation.py <Scene>`` with ``cwd=job_root`` and
passes NO ``-o``/``--media_dir`` flags, so Manim writes its mp4 to its DEFAULT
location under the job dir's media tree
(``media/videos/animation/480p15/<Scene>.mp4``) rather than to
``job_root/video_silent.mp4``. The sandbox call on its own therefore does not
place the file at ``VIDEO_SILENT_NAME``; the moving/renaming to
``video_silent.mp4`` is the job of higher-level orchestration, not
``run_render_sandbox``. So this test LOCATES Manim's actual output mp4 under the
job dir and validates THAT file (approach (b) in the task), which keeps
``build_render_command`` unchanged while still exercising the real render +
ffprobe end to end.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from vg.main import check_ffmpeg_available
from vg.render_video import (
    EXPECTED_MANIM_VERSION,
    CHECK_DECODES,
    CHECK_EXISTS,
    _installed_manim_version,
    extract_scene_name,
    run_render_sandbox,
    static_checks,
    validate_silent_video,
)

# The checked-in offline fixture scene (see module docstring).
_SCENE_FIXTURE = Path(__file__).parent / "data" / "known_good_scene.py"

# A generous ceiling kept BELOW the sandbox's 300 s budget. The scene is tiny
# and renders in a few seconds at -ql; the explicit timeout here is the sandbox
# wall-clock budget passed to run_render_sandbox (Req 13.6, Req 3.9).
_RENDER_TIMEOUT_S = 300


def _manim_importable_at_expected_version() -> bool:
    """True iff ``manim`` imports and reports exactly the expected version."""
    try:
        import manim  # noqa: F401, PLC0415 - probe import for the skip guard
    except Exception:  # pragma: no cover - skip guard, environment dependent
        return False
    try:
        return _installed_manim_version() == EXPECTED_MANIM_VERSION
    except Exception:  # pragma: no cover - skip guard, environment dependent
        return False


def _find_rendered_mp4(job_root: Path, scene_name: str) -> Path | None:
    """Locate Manim's actual rendered mp4 under ``job_root`` (default media tree).

    Manim's ``render`` writes to ``media/videos/<file>/<quality>/<Scene>.mp4`` by
    default. Rather than hard-code the quality folder, search the job dir for an
    mp4 and prefer one whose stem matches the scene name.
    """
    candidates = sorted(job_root.rglob("*.mp4"))
    if not candidates:
        return None
    for candidate in candidates:
        if candidate.stem == scene_name:
            return candidate
    # Fall back to the first mp4 found if the scene-named file isn't present.
    return candidates[0]


def test_known_good_scene_renders_non_corrupt_video(tmp_path: Path) -> None:
    """Render the known-good scene for real and assert a non-corrupt mp4 (Req 13.6)."""
    # --- Skip guards: never FAIL when the toolchain is simply absent ---------
    if not check_ffmpeg_available():
        pytest.skip("FFmpeg not available on PATH")
    if shutil.which("ffprobe") is None:
        pytest.skip("ffprobe not available on PATH")
    if not _manim_importable_at_expected_version():
        pytest.skip(
            f"Manim {EXPECTED_MANIM_VERSION} not importable in this environment"
        )
    assert _SCENE_FIXTURE.is_file(), f"missing scene fixture: {_SCENE_FIXTURE}"

    # --- Arrange: write the fixture scene into a temp job dir as animation.py -
    job_root = tmp_path / "job"
    job_root.mkdir()
    animation_path = job_root / "animation.py"
    animation_path.write_text(
        _SCENE_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8"
    )

    # Resolve the scene name the same way the real pipeline does (AST parse).
    scene_name = extract_scene_name(animation_path)
    assert scene_name == "KnownGoodScene"

    # Static checks are part of the real pipeline; the fixture must pass them.
    static = static_checks(animation_path)
    assert static.ok, f"known-good scene failed static checks: {static.detail}"

    # --- Act: render through the REAL restricted-subprocess sandbox ----------
    sandbox = run_render_sandbox(
        animation_path,
        job_root,
        scene_name,
        timeout_s=_RENDER_TIMEOUT_S,
        quality="-ql",
    )

    assert not sandbox.timed_out, (
        f"render exceeded {_RENDER_TIMEOUT_S}s budget. stderr:\n{sandbox.stderr}"
    )
    assert sandbox.returncode == 0, (
        f"real Manim render exited {sandbox.returncode}. stderr:\n{sandbox.stderr}"
    )

    # --- Locate Manim's actual output mp4 under the job dir's media tree -----
    rendered = _find_rendered_mp4(job_root, scene_name)
    assert rendered is not None, (
        "no .mp4 was produced under the job dir. stdout:\n"
        f"{sandbox.stdout}\nstderr:\n{sandbox.stderr}"
    )
    assert rendered.is_file(), f"expected a rendered file at {rendered}"
    assert rendered.stat().st_size > 0, "rendered mp4 is empty (corrupt output)"

    # --- Assert: the REAL ffprobe confirms a NON-CORRUPT, decodable video ----
    # Resolution/fps/duration are relaxed (we pass the measured-agnostic point of
    # Req 13.6: a decodable, non-corrupt file). We only require the 'exists' and
    # 'decodes' checks to pass against the real ffprobe. Expected numbers are
    # deliberately permissive so a -ql 480p15 render still satisfies them where
    # they happen to match, but we assert ONLY on exists + decodes.
    checks = validate_silent_video(
        rendered,
        expected_width=854,   # -ql default width (not asserted below)
        expected_height=480,  # -ql default height (not asserted below)
        expected_fps=15.0,    # -ql default fps (not asserted below)
        expected_duration_s=0.6,  # ~run_time + wait (not asserted below)
    )
    by_name = {check.name: check for check in checks}

    assert by_name[CHECK_EXISTS].passed, (
        f"'exists' check failed: {by_name[CHECK_EXISTS].measured}"
    )
    assert by_name[CHECK_DECODES].passed, (
        "ffprobe reports the output does not decode as video (corrupt): "
        f"{by_name[CHECK_DECODES].measured}"
    )
