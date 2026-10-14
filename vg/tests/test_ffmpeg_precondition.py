"""Unit tests for the FFmpeg precondition check (Req 12.1, 12.2, 12.3).

Covers the four decision paths of ``check_ffmpeg_available``:

- available: both ``ffmpeg`` and ``ffprobe`` resolve on PATH and the
  ``ffmpeg -version`` probe exits 0 within the timeout -> ``True`` (Req 12.1).
- missing: an executable is not resolvable on PATH -> ``False`` (Req 12.2).
- probe non-zero exit: the version probe runs but fails -> ``False``.
- timeout: the probe does not complete within the budget -> ``False`` (Req 12.3).

``shutil.which`` and ``subprocess.run`` are patched on ``vg.main`` so no real
FFmpeg process is ever spawned, and the probe invocation is asserted to use an
argument list (never a shell string).
"""
import subprocess

from vg.main import check_ffmpeg_available


class _Completed:
    """Minimal stand-in for ``subprocess.CompletedProcess``."""

    def __init__(self, returncode: int = 0):
        self.returncode = returncode
        self.stdout = "ffmpeg version 6.0\n"
        self.stderr = ""


def _which_all_resolved(name):
    """``shutil.which`` stand-in: every FFmpeg tool resolves on PATH."""
    return f"/usr/bin/{name}"


def _which_none(name):
    """``shutil.which`` stand-in: nothing resolves on PATH."""
    return None


def test_available_when_resolved_and_probe_succeeds(monkeypatch):
    # which resolves ffmpeg + ffprobe and `ffmpeg -version` exits 0 -> available.
    recorded = {}

    def _run(args, **kwargs):
        assert isinstance(args, list), "ffmpeg must be invoked with an argument list"
        recorded["args"] = args
        recorded["timeout"] = kwargs.get("timeout")
        return _Completed(returncode=0)

    monkeypatch.setattr("vg.main.shutil.which", _which_all_resolved)
    monkeypatch.setattr("vg.main.subprocess.run", _run)

    assert check_ffmpeg_available() is True
    # Probe uses an argument list and a bounded (default 5 s) timeout.
    assert recorded["args"] == ["ffmpeg", "-version"]
    assert recorded["timeout"] == 5


def test_passes_custom_timeout_to_probe(monkeypatch):
    recorded = {}

    def _run(args, **kwargs):
        recorded["timeout"] = kwargs.get("timeout")
        return _Completed(returncode=0)

    monkeypatch.setattr("vg.main.shutil.which", _which_all_resolved)
    monkeypatch.setattr("vg.main.subprocess.run", _run)

    assert check_ffmpeg_available(timeout_s=3) is True
    assert recorded["timeout"] == 3


def test_unavailable_when_ffmpeg_missing(monkeypatch):
    # Nothing on PATH -> unavailable, and the probe is never attempted (Req 12.2).
    def _run_should_not_be_called(args, **kwargs):
        raise AssertionError("subprocess.run must not run when ffmpeg is missing")

    monkeypatch.setattr("vg.main.shutil.which", _which_none)
    monkeypatch.setattr("vg.main.subprocess.run", _run_should_not_be_called)

    assert check_ffmpeg_available() is False


def test_unavailable_when_ffprobe_missing(monkeypatch):
    # ffmpeg resolves but ffprobe does not: the whole toolchain is required.
    def _which(name):
        return "/usr/bin/ffmpeg" if name == "ffmpeg" else None

    monkeypatch.setattr("vg.main.shutil.which", _which)
    monkeypatch.setattr(
        "vg.main.subprocess.run",
        lambda args, **kwargs: (_ for _ in ()).throw(
            AssertionError("probe must not run when ffprobe is missing")
        ),
    )

    assert check_ffmpeg_available() is False


def test_unavailable_when_probe_exits_nonzero(monkeypatch):
    # Resolvable on PATH but the version probe fails -> unavailable.
    monkeypatch.setattr("vg.main.shutil.which", _which_all_resolved)
    monkeypatch.setattr(
        "vg.main.subprocess.run", lambda args, **kwargs: _Completed(returncode=1)
    )

    assert check_ffmpeg_available() is False


def test_unavailable_when_probe_times_out(monkeypatch):
    # A non-completing check is treated as unavailable (Req 12.3).
    def _timeout(args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args, timeout=kwargs.get("timeout", 5))

    monkeypatch.setattr("vg.main.shutil.which", _which_all_resolved)
    monkeypatch.setattr("vg.main.subprocess.run", _timeout)

    assert check_ffmpeg_available() is False


def test_unavailable_when_probe_raises_oserror(monkeypatch):
    # Resolved path is not executable / spawn fails -> unavailable (Req 12.2).
    def _oserror(args, **kwargs):
        raise OSError("not executable")

    monkeypatch.setattr("vg.main.shutil.which", _which_all_resolved)
    monkeypatch.setattr("vg.main.subprocess.run", _oserror)

    assert check_ffmpeg_available() is False
