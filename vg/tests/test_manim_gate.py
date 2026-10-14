"""Unit tests for the Manim version gate and API introspection.

Tag: Feature: engineering-video-generator, Task 7.1
Validates: Requirements 2.2, 2.3

Covers:
- `check_manim_version` returns the expected version on the installed env and
  raises a detected-vs-expected error on a mismatch (Req 2.3).
- `introspect_manim_api` returns a non-empty API surface containing well-known
  Manim symbols such as `Scene` (Req 2.2).
"""
import pytest

from vg import render_video
from vg.render_video import (
    EXPECTED_MANIM_VERSION,
    ManimVersionError,
    check_manim_version,
    introspect_manim_api,
)


def test_expected_version_constant_is_pinned() -> None:
    """The pipeline is pinned to Manim 0.22.0 (Req 2.3)."""
    assert EXPECTED_MANIM_VERSION == "0.22.0"


def test_check_manim_version_passes_on_installed_env() -> None:
    """On the installed env (Manim 0.22.0) the gate returns the version (Req 2.3)."""
    assert check_manim_version() == EXPECTED_MANIM_VERSION


def test_check_manim_version_rejects_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-0.22.0 version aborts with a detected-vs-expected error (Req 2.3)."""
    monkeypatch.setattr(
        render_video, "_installed_manim_version", lambda: "0.21.0"
    )
    with pytest.raises(ManimVersionError) as excinfo:
        check_manim_version()

    err = excinfo.value
    assert err.detected == "0.21.0"
    assert err.expected == EXPECTED_MANIM_VERSION
    message = str(err)
    assert "0.21.0" in message
    assert EXPECTED_MANIM_VERSION in message


def test_introspect_manim_api_returns_public_symbols() -> None:
    """The introspected API surface is non-empty and contains core symbols (Req 2.2)."""
    api = introspect_manim_api()
    assert isinstance(api, frozenset)
    assert api, "introspected Manim API surface must not be empty"
    assert "Scene" in api
    # Public-only: dunder/underscore names are excluded from the surface.
    assert not any(name.startswith("_") for name in api)
