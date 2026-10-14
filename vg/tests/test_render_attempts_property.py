"""Property test for the bounded `test_and_render` repair loop.

Feature: engineering-video-generator, Property 7
Property 7: Render attempts never exceed three and record the attempt count.
Validates: Requirements 3.5, 3.6

``test_and_render`` wires static checks -> restricted-subprocess render ->
ffprobe media validation into a bounded repair loop. The contract this test
pins down (design.md, Req 3.5, 3.6):

- At MOST ``MAX_ATTEMPTS`` (== 3) total attempts: one initial attempt plus at
  most two repairs. ``result.attempts`` is therefore ALWAYS in ``1..3`` (Req 3.5).
- The loop stops the instant an attempt fully succeeds (static ok + sandbox
  exit 0 + every media check passing). If attempt ``k`` (1-based, ``k <= 3``) is
  the first fully-successful one, ``result.success`` is ``True`` and
  ``result.attempts == k`` -- and NO further attempts run (Req 3.5).
- When all three attempts fail, ``result.success`` is ``False``,
  ``result.attempts == 3``, ``failed_phase`` is one of the valid phases
  (``static`` | ``render`` | ``timeout`` | ``validation``), ``error_detail`` is
  set, and ``render_report.json`` is written and preserved (Req 3.6, 3.8).

Approach
--------
Outcomes are driven per attempt by STATEFUL FAKES that consult a shared
mutable attempt counter and return the pre-generated outcome for that attempt.
``animation.py`` is kept valid (so static checks pass and the scene name
resolves) and failures are injected through the sandbox and probe seams:

- ``"render_fail"``  -> sandbox returncode != 0  -> failed_phase "render"
- ``"timeout"``      -> sandbox timed_out         -> failed_phase "timeout"
- ``"validate_fail"``-> sandbox ok, probe ok=False stand-in via wrong metadata
                         so a media check fails -> failed_phase "validation"
- ``"ok"``           -> sandbox exit 0 (writes the video) + matching probe so
                         validate_silent_video passes every check.

A SECOND property covers static failures directly: the repair seam writes
broken Python on demand so a chosen attempt fails ``static_checks`` before the
sandbox is ever reached.

Each example counts how many times the sandbox + probe seams were invoked and
asserts that count equals the number of attempts actually run (<= 3) -- proving
the loop neither under- nor over-runs. Nothing real is spawned: the sandbox,
ffprobe probe, and repair LLM call are all injected (Req 13.4). A fresh temp
dir per example keeps ``animation.py``/``render_report.json`` isolated.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from vg.models import RenderReport
from vg.render_video import (
    MAX_ATTEMPTS,
    RENDER_REPORT_NAME,
    MediaProbe,
    SandboxResult,
    VIDEO_SILENT_NAME,
    test_and_render,
)

# --------------------------------------------------------------------------- #
# Fixed render target. The "ok" outcome reports exactly these so every media
# check in validate_silent_video passes; non-"ok" outcomes deviate on purpose.
# --------------------------------------------------------------------------- #
EXPECTED_W = 1920
EXPECTED_H = 1080
EXPECTED_FPS = 30.0
EXPECTED_DURATION = 1.0

# Outcomes that are reachable through the sandbox/probe seams while keeping the
# source valid (static always passes). "static_fail" is covered by a separate
# property that drives broken source through the repair seam.
_SANDBOX_OUTCOMES = ["render_fail", "timeout", "validate_fail", "ok"]

VALID_PHASES = {"static", "render", "timeout", "validation"}

# A valid, parseable scene file referencing only real manim symbols, so
# static_checks' real ast.parse/py_compile pass and extract_scene_name finds a
# scene. The sandbox/ffprobe are faked so Manim never actually runs on it.
_GOOD_SOURCE = (
    "from manim import Scene, Text\n\n\n"
    "class Explainer(Scene):\n"
    "    def construct(self):\n"
    "        self.add(Text('TCP'))\n"
)

# Broken source: a syntax error fails static_checks' parse stage.
_BROKEN_SOURCE = "from manim import Scene\n\nclass Explainer(Scene:\n    pass\n"


class _FakeConfig:
    """Minimal Config stand-in; only the render dimensions/fps are read."""

    render_width = EXPECTED_W
    render_height = EXPECTED_H
    render_fps = EXPECTED_FPS
    api_timeout_s = 60


def _attempt_outcomes(outcomes: list[str]) -> list[str]:
    """Expand a generated sequence to exactly MAX_ATTEMPTS per-attempt outcomes.

    The loop may run more attempts than the generated list has entries (a short
    list of all-failing outcomes still drives three attempts). We pad by
    REPEATING the last generated outcome so every attempt the loop could reach
    has a defined behaviour, and truncate anything past MAX_ATTEMPTS since those
    attempts are never reached.
    """
    expanded = list(outcomes[:MAX_ATTEMPTS])
    while len(expanded) < MAX_ATTEMPTS:
        expanded.append(expanded[-1])
    return expanded


def _first_ok_index(outcomes: list[str]) -> int | None:
    """Return the 1-based index of the first "ok" within the reachable attempts.

    The loop runs at most MAX_ATTEMPTS attempts, so an "ok" sitting past that is
    never reached. Returns ``None`` when no reachable attempt is "ok".
    """
    for i, outcome in enumerate(outcomes, start=1):
        if outcome == "ok":
            return i
    return None


class _SandboxDriver:
    """Stateful sandbox/probe seams driven by a per-attempt outcome list.

    A single shared attempt counter is advanced by the sandbox seam (which runs
    once per attempt that reaches rendering) and read by the probe seam (which
    runs only on an "ok"/"validate_fail" attempt, i.e. after a 0-exit render).
    This lets one generated ``outcomes`` list dictate exactly what each attempt
    does, and lets the test assert how many times each seam was invoked.
    """

    def __init__(self, outcomes: list[str]) -> None:
        self.outcomes = outcomes
        self.sandbox_calls = 0
        self.probe_calls = 0

    def sandbox(self, command, cwd, env, timeout_s) -> SandboxResult:
        # The attempt index for THIS sandbox call (1-based).
        idx = self.sandbox_calls
        self.sandbox_calls += 1
        outcome = self.outcomes[idx]

        if outcome == "render_fail":
            return SandboxResult(
                returncode=1, stdout="", stderr="NameError: Circle", timed_out=False
            )
        if outcome == "timeout":
            return SandboxResult(
                returncode=None, stdout="", stderr="killed", timed_out=True
            )
        # "ok" and "validate_fail" both produce a clean 0-exit render; the probe
        # seam decides whether media validation passes. Write the video so the
        # `exists` check passes.
        (Path(cwd) / VIDEO_SILENT_NAME).write_bytes(b"\x00fake-mp4")
        return SandboxResult(returncode=0, stdout="ok", stderr="", timed_out=False)

    def probe(self, video_path: Path) -> MediaProbe:
        # The probe is reached only after a 0-exit render, which happens for an
        # "ok" or "validate_fail" attempt. The attempt index is sandbox_calls-1
        # because the sandbox for this attempt already advanced the counter.
        idx = self.sandbox_calls - 1
        self.probe_calls += 1
        outcome = self.outcomes[idx]
        if outcome == "validate_fail":
            # Wrong resolution -> the resolution check fails -> validation phase.
            return MediaProbe(ok=True, width=640, height=480, fps=EXPECTED_FPS, duration_s=EXPECTED_DURATION)
        # "ok": matching metadata so every media check passes.
        return MediaProbe(
            ok=True, width=EXPECTED_W, height=EXPECTED_H, fps=EXPECTED_FPS, duration_s=EXPECTED_DURATION
        )


def _write(path: Path, source: str) -> Path:
    path.write_text(source, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Property 7 - sandbox/validation-driven outcome sequences
# --------------------------------------------------------------------------- #
@settings(max_examples=200, deadline=None)
@given(outcomes=st.lists(st.sampled_from(_SANDBOX_OUTCOMES), min_size=1, max_size=5))
def test_render_attempts_bounded_and_counted(outcomes: list[str]) -> None:
    """Feature: engineering-video-generator, Property 7.

    Over any sequence of per-attempt render/validation outcomes, the loop runs
    at most 3 attempts, stops at the first fully-successful one, and records the
    exact attempt count; on all-fail it reports a valid phase + detail and
    writes render_report.json (Req 3.5, 3.6).
    """
    attempt_outcomes = _attempt_outcomes(outcomes)
    first_ok = _first_ok_index(attempt_outcomes)

    with tempfile.TemporaryDirectory() as tmp_dir:
        root = Path(tmp_dir)
        animation = _write(root / "animation.py", _GOOD_SOURCE)
        driver = _SandboxDriver(attempt_outcomes)

        # The repair seam keeps the source valid so static checks always pass
        # and the loop keeps reaching the (seam-driven) sandbox each attempt.
        repair_calls: list[str] = []

        def repair(detail, source):
            repair_calls.append(detail)
            return _GOOD_SOURCE

        result = test_and_render(
            animation,
            root,
            _FakeConfig(),
            repair=repair,
            sandbox_runner=driver.sandbox,
            probe=driver.probe,
            expected_duration_s=EXPECTED_DURATION,
        )

        # --- Invariant: attempts is ALWAYS in 1..3 (Req 3.5) ----------------
        assert 1 <= result.attempts <= MAX_ATTEMPTS
        assert MAX_ATTEMPTS == 3

        if first_ok is not None:
            # Success stops at the first reachable "ok" attempt (Req 3.5).
            assert result.success is True
            assert result.attempts == first_ok
            assert result.failed_phase is None
            assert result.error_detail is None
            assert result.output_path == root / VIDEO_SILENT_NAME

            # The loop ran exactly `first_ok` attempts and no more: the sandbox
            # seam fired once per attempt, so its call count equals attempts.
            assert driver.sandbox_calls == first_ok
            # Exactly one repair happens between consecutive attempts.
            assert len(repair_calls) == first_ok - 1
        else:
            # No reachable "ok": the loop exhausts all three attempts (Req 3.6).
            assert result.success is False
            assert result.attempts == MAX_ATTEMPTS
            assert result.failed_phase in VALID_PHASES
            assert result.error_detail  # non-empty description recorded
            assert result.output_path is None

            # Every one of the three attempts reached the sandbox (source stays
            # valid), so the sandbox seam fired exactly MAX_ATTEMPTS times.
            assert driver.sandbox_calls == MAX_ATTEMPTS
            # Two repairs between the three attempts.
            assert len(repair_calls) == MAX_ATTEMPTS - 1

            # The last attempt's phase matches its generated outcome.
            last_outcome = attempt_outcomes[MAX_ATTEMPTS - 1]
            expected_phase = {
                "render_fail": "render",
                "timeout": "timeout",
                "validate_fail": "validation",
            }[last_outcome]
            assert result.failed_phase == expected_phase

        # The probe only runs on a 0-exit render ("ok"/"validate_fail"); it must
        # never run more than the sandbox did (Req 3.5 bound holds for it too).
        assert driver.probe_calls <= driver.sandbox_calls <= MAX_ATTEMPTS

        # --- render_report.json always written and consistent (Req 3.6, 3.8) #
        report_path = root / RENDER_REPORT_NAME
        assert report_path.is_file()
        report = RenderReport.model_validate_json(report_path.read_text())
        assert report.success is result.success
        assert report.attempts == result.attempts
        assert 1 <= report.attempts <= MAX_ATTEMPTS


# --------------------------------------------------------------------------- #
# Property 7 - static-failure sequences (driven via the repair seam)
# --------------------------------------------------------------------------- #
@settings(max_examples=200, deadline=None)
@given(
    # Whether each of the (up to 3) attempts fails static checks. The first
    # entry controls the INITIAL file; later entries control what the repair
    # seam writes for the next attempt.
    static_fails=st.lists(st.booleans(), min_size=1, max_size=3),
)
def test_static_failures_respect_the_attempt_bound(static_fails: list[str]) -> None:
    """Feature: engineering-video-generator, Property 7.

    When attempts fail at the STATIC phase, the loop still runs at most three
    attempts, stops at the first attempt whose source passes static checks (then
    renders and succeeds), and on all-static-fail records failed_phase "static"
    with attempts == 3 and a preserved report (Req 3.5, 3.6).
    """
    # Pad/truncate the per-attempt static-fail plan to exactly MAX_ATTEMPTS so
    # indexing is simple; attempts beyond what the loop runs are ignored.
    plan = (list(static_fails) + [False, False, False])[:MAX_ATTEMPTS]

    # The 1-based index of the first attempt that passes static checks, or None
    # if all three fail. The first non-failing attempt renders cleanly and
    # succeeds.
    first_pass = next((i for i, bad in enumerate(plan, start=1) if not bad), None)

    with tempfile.TemporaryDirectory() as tmp_dir:
        root = Path(tmp_dir)
        # Attempt 1 source: broken iff the plan says attempt 1 fails static.
        initial = _BROKEN_SOURCE if plan[0] else _GOOD_SOURCE
        animation = _write(root / "animation.py", initial)

        sandbox_calls = {"n": 0}

        def ok_sandbox(command, cwd, env, timeout_s) -> SandboxResult:
            sandbox_calls["n"] += 1
            (Path(cwd) / VIDEO_SILENT_NAME).write_bytes(b"\x00fake-mp4")
            return SandboxResult(returncode=0, stdout="ok", stderr="", timed_out=False)

        def passing_probe(video_path: Path) -> MediaProbe:
            return MediaProbe(
                ok=True, width=EXPECTED_W, height=EXPECTED_H, fps=EXPECTED_FPS, duration_s=EXPECTED_DURATION
            )

        # The repair seam writes the source for the NEXT attempt. It is called
        # after attempt k fails, to prepare attempt k+1 (1-based k == len of
        # repair_calls+1 before this call). We write broken/good per the plan.
        repair_calls = {"n": 0}

        def repair(detail, source):
            # This repair prepares attempt (repair_calls+2) [1-based]: it ran
            # after attempt index (repair_calls+1). The next attempt is index
            # repair_calls+2 (1-based) -> plan position repair_calls+1 (0-based).
            next_attempt_zero_based = repair_calls["n"] + 1
            repair_calls["n"] += 1
            if next_attempt_zero_based < len(plan) and plan[next_attempt_zero_based]:
                return _BROKEN_SOURCE
            return _GOOD_SOURCE

        result = test_and_render(
            animation,
            root,
            _FakeConfig(),
            repair=repair,
            sandbox_runner=ok_sandbox,
            probe=passing_probe,
            expected_duration_s=EXPECTED_DURATION,
        )

        # attempts always bounded (Req 3.5).
        assert 1 <= result.attempts <= MAX_ATTEMPTS

        if first_pass is not None:
            # The first static-passing attempt renders cleanly and succeeds.
            assert result.success is True
            assert result.attempts == first_pass
            assert result.failed_phase is None
            # The sandbox is only reached by the one static-passing attempt
            # (earlier attempts fail before rendering).
            assert sandbox_calls["n"] == 1
        else:
            # All three attempts fail static checks -> exhaustion at "static".
            assert result.success is False
            assert result.attempts == MAX_ATTEMPTS
            assert result.failed_phase == "static"
            assert result.error_detail
            assert result.output_path is None
            # The sandbox never ran: every attempt failed before rendering.
            assert sandbox_calls["n"] == 0

        # Report always present and consistent (Req 3.6, 3.8).
        report_path = root / RENDER_REPORT_NAME
        assert report_path.is_file()
        report = RenderReport.model_validate_json(report_path.read_text())
        assert report.success is result.success
        assert report.attempts == result.attempts
