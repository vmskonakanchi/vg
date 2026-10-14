"""Unit tests for the restricted-subprocess sandbox (task 7.5).

Tag: Feature: engineering-video-generator, Task 7.5
Validates: Requirements 3.2, 3.7, 3.9, 7.6

These tests exercise the sandbox pieces in isolation and WITHOUT ever spawning
a real Manim process:

- `build_render_command` returns a plain argv LIST (never a shell string) that
  references `sys.executable`, `-m manim render`, the quality flag, and the
  animation path as a single element (Req 7.6).
- `build_scrubbed_env` copies only the allowlisted keys and EXCLUDES
  OPENROUTER_API_KEY and other secrets, while always keeping PATH (Req 3.7).
- `run_render_sandbox` composes the command + scrubbed env and hands them to an
  injected runner, so the normal-run contract (returncode/stdout/stderr) and
  the timeout contract (`timed_out=True` + process-group kill) are both
  verified against fakes (Req 3.2, 3.9).

The real `subprocess.Popen` path's timeout branch is exercised by patching
`subprocess.Popen` with a fake whose `communicate` raises `TimeoutExpired`, and
by patching `os.killpg` so no real signal is ever sent.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from vg import render_video
from vg.render_video import (
    DEFAULT_QUALITY_FLAG,
    SANDBOX_TIMEOUT_S,
    SandboxResult,
    build_render_command,
    build_scrubbed_env,
    run_render_sandbox,
)


# --------------------------------------------------------------------------- #
# build_render_command — fixed argv list, no shell string (Req 7.6)
# --------------------------------------------------------------------------- #
def test_build_render_command_is_argument_list_not_shell_string() -> None:
    """The command is a list[str] referencing the interpreter and file path (Req 7.6)."""
    animation_path = Path("/jobs/abc/animation.py")
    command = build_render_command(animation_path, "MyScene")

    # It MUST be a list (argv), never a single shell string.
    assert isinstance(command, list)
    assert all(isinstance(part, str) for part in command)

    # Exact fixed argv shape, with the generated file referenced by path.
    assert command == [
        sys.executable,
        "-m",
        "manim",
        "render",
        DEFAULT_QUALITY_FLAG,
        str(animation_path),
        "MyScene",
    ]

    # The animation path appears as its OWN argv element, never embedded in a
    # larger shell token (nothing contains it as a substring besides itself).
    assert command.count(str(animation_path)) == 1
    assert command[0] == sys.executable


def test_build_render_command_honours_quality_flag() -> None:
    """A caller-supplied quality flag is placed as a single fixed argv token."""
    command = build_render_command(Path("/j/animation.py"), "S", quality="-qh")
    assert "-qh" in command
    assert command.index("-qh") == 4


# --------------------------------------------------------------------------- #
# build_scrubbed_env — allowlist only, secrets excluded (Req 3.7)
# --------------------------------------------------------------------------- #
def test_scrubbed_env_excludes_secrets_and_keeps_path() -> None:
    """OPENROUTER_API_KEY and other secrets are stripped; PATH is kept (Req 3.7)."""
    source = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/home/user",
        "OPENROUTER_API_KEY": "sk-super-secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "SOME_TOKEN": "tok",
        "DATABASE_URL": "postgres://u:p@h/db",
    }

    env = build_scrubbed_env(source)

    # The allowlisted, non-secret key survives...
    assert env["PATH"] == "/usr/local/bin:/usr/bin:/bin"
    assert env["HOME"] == "/home/user"

    # ...and NONE of the secrets do — neither as keys nor as values anywhere.
    assert "OPENROUTER_API_KEY" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "SOME_TOKEN" not in env
    assert "DATABASE_URL" not in env
    for secret_value in ("sk-super-secret", "aws-secret", "tok", "postgres://u:p@h/db"):
        assert secret_value not in env.values()


def test_scrubbed_env_supplies_fallback_path_when_absent() -> None:
    """When the source env has no PATH, a sane fallback keeps FFmpeg discoverable."""
    env = build_scrubbed_env({"OPENROUTER_API_KEY": "sk-x"})
    assert env.get("PATH")  # non-empty
    assert "OPENROUTER_API_KEY" not in env


def test_scrubbed_env_defaults_to_os_environ_without_leaking_secret(monkeypatch) -> None:
    """With no source_env, it reads os.environ but still drops the secret (Req 3.7)."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-live-should-not-leak")
    monkeypatch.setenv("PATH", "/custom/bin")

    env = build_scrubbed_env()

    assert env["PATH"] == "/custom/bin"
    assert "OPENROUTER_API_KEY" not in env
    assert "sk-live-should-not-leak" not in env.values()


# --------------------------------------------------------------------------- #
# run_render_sandbox — composition + runner seam (Req 3.2, 3.9)
# --------------------------------------------------------------------------- #
def test_run_render_sandbox_normal_run_returns_captured_output() -> None:
    """A successful run surfaces returncode/stdout/stderr and timed_out=False (Req 3.2)."""
    captured: dict[str, object] = {}

    def fake_runner(command, cwd, env, timeout_s) -> SandboxResult:
        captured["command"] = command
        captured["cwd"] = cwd
        captured["env"] = env
        captured["timeout_s"] = timeout_s
        return SandboxResult(returncode=0, stdout="rendered ok", stderr="", timed_out=False)

    result = run_render_sandbox(
        Path("/jobs/abc/animation.py"),
        Path("/jobs/abc"),
        "MyScene",
        runner=fake_runner,
    )

    assert result == SandboxResult(returncode=0, stdout="rendered ok", stderr="", timed_out=False)

    # The runner received the fixed argv list, the job root as cwd, a scrubbed
    # env (no secret), and the default 300 s budget.
    assert captured["command"][0] == sys.executable
    assert captured["command"][-1] == "MyScene"
    assert captured["cwd"] == Path("/jobs/abc")
    assert captured["timeout_s"] == SANDBOX_TIMEOUT_S
    assert "OPENROUTER_API_KEY" not in captured["env"]  # type: ignore[operator]


def test_run_render_sandbox_timeout_contract(monkeypatch) -> None:
    """A simulated timeout yields timed_out=True with stderr preserved (Req 3.9)."""

    def timing_out_runner(command, cwd, env, timeout_s) -> SandboxResult:
        return SandboxResult(
            returncode=None,
            stdout="partial",
            stderr="killed after timeout",
            timed_out=True,
        )

    result = run_render_sandbox(
        Path("/jobs/abc/animation.py"),
        Path("/jobs/abc"),
        "MyScene",
        timeout_s=1,
        runner=timing_out_runner,
    )

    assert result.timed_out is True
    assert result.returncode is None
    assert result.stderr == "killed after timeout"


# --------------------------------------------------------------------------- #
# _default_sandbox_runner — real Popen path, faked so nothing spawns Manim
# --------------------------------------------------------------------------- #
class _FakePopen:
    """Stand-in for subprocess.Popen that NEVER launches a real process.

    `behaviour="ok"` returns captured output; `behaviour="timeout"` raises
    TimeoutExpired on the first communicate() to drive the process-group-kill
    branch, then returns drained output on the second call.
    """

    def __init__(self, behaviour: str) -> None:
        self._behaviour = behaviour
        self.pid = 4242
        self.returncode = 0 if behaviour == "ok" else -signal.SIGKILL
        self._communicate_calls = 0
        self.waited = False

    def communicate(self, timeout=None):
        self._communicate_calls += 1
        if self._behaviour == "timeout" and self._communicate_calls == 1:
            raise subprocess.TimeoutExpired(cmd="manim", timeout=timeout)
        if self._behaviour == "timeout":
            return ("partial-out", "partial-err")
        return ("ok-out", "")

    def wait(self, timeout=None):
        self.waited = True
        return self.returncode


def test_default_runner_success_path(monkeypatch) -> None:
    """The default runner captures stdout/stderr and reports no timeout."""
    fake = _FakePopen("ok")
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: fake)

    result = render_video._default_sandbox_runner(
        [sys.executable, "-m", "manim", "render", "-ql", "/j/animation.py", "S"],
        Path("/j"),
        {"PATH": "/usr/bin"},
        300,
    )

    assert result.timed_out is False
    assert result.returncode == 0
    assert result.stdout == "ok-out"


def test_default_runner_timeout_kills_process_group(monkeypatch) -> None:
    """On timeout the runner kills the whole process group and sets timed_out (Req 3.9).

    os.killpg is patched so NO real signal is ever delivered; we only assert it
    is invoked against the child's group id with the escalation signals.
    """
    fake = _FakePopen("timeout")
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: fake)
    monkeypatch.setattr(os, "getpgid", lambda pid: pid)

    killpg_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: killpg_calls.append((pgid, sig)))

    # Force the SIGTERM grace wait to "time out" so SIGKILL escalation fires too.
    def wait_times_out(timeout=None):
        raise subprocess.TimeoutExpired(cmd="manim", timeout=timeout)

    monkeypatch.setattr(fake, "wait", wait_times_out)

    result = render_video._default_sandbox_runner(
        [sys.executable, "-m", "manim", "render", "-ql", "/j/animation.py", "S"],
        Path("/j"),
        {"PATH": "/usr/bin"},
        1,
    )

    assert result.timed_out is True
    # The child's process group (pid 4242) was signalled: SIGTERM then SIGKILL.
    assert (4242, signal.SIGTERM) in killpg_calls
    assert (4242, signal.SIGKILL) in killpg_calls


def test_module_imports_cleanly() -> None:
    """The render_video module imports without side effects (sanity)."""
    assert hasattr(render_video, "run_render_sandbox")
    assert render_video.SANDBOX_TIMEOUT_S == 300
