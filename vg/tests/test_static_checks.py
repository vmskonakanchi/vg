"""Unit tests for the static-check pass over generated animation code (task 7.3).

Tag: Feature: engineering-video-generator, Task 7.3
Validates: Requirements 3.1 (and the light Manim symbol check, Req 2.2)

These tests exercise `static_checks` directly against small source files
written to a tmp dir. They cover the three deterministic stages:

- Valid code using only real manim symbols passes (and stays within the 30 s
  budget) (Req 3.1).
- A syntax error fails at the parse phase (Req 3.1).
- Code importing a non-existent manim symbol (`from manim import NotARealSymbol`)
  fails naming the missing symbol (Req 2.2).
- Code referencing `manim.NotAThing` as an attribute fails naming it (Req 2.2).
- A star import (`from manim import *`) is tolerated / skipped (Req 2.2).

The symbol check is driven by an injected API surface so it is fully offline
and independent of the installed Manim; the default path (introspection) is
also smoke-tested once.
"""
from __future__ import annotations

from pathlib import Path

from vg.render_video import (
    STATIC_CHECK_BUDGET_S,
    StaticCheckResult,
    introspect_manim_api,
    static_checks,
)

# A small, stable API surface for the offline symbol-check tests. It contains
# only the names the fixtures below legitimately reference.
_FAKE_SURFACE = frozenset({"Scene", "Text", "Circle", "Create"})


def _write(tmp_path: Path, source: str) -> Path:
    """Write `source` to animation.py under tmp_path and return the path."""
    path = tmp_path / "animation.py"
    path.write_text(source, encoding="utf-8")
    return path


def test_valid_code_with_real_symbols_passes(tmp_path: Path) -> None:
    """Syntactically valid code using only known symbols passes (Req 3.1)."""
    source = (
        "from manim import Scene, Text\n\n\n"
        "class Explainer(Scene):\n"
        "    def construct(self):\n"
        "        self.add(Text('hi'))\n"
    )
    result = static_checks(_write(tmp_path, source), api_surface=_FAKE_SURFACE)

    assert isinstance(result, StaticCheckResult)
    assert result.ok is True
    assert result.phase == "ok"
    assert result.missing_symbols == ()
    # The pass completes well within the 30 s budget (Req 3.1).
    assert 0.0 <= result.elapsed_s < STATIC_CHECK_BUDGET_S


def test_syntax_error_fails_at_parse(tmp_path: Path) -> None:
    """A syntax error fails the pass at the parse phase (Req 3.1)."""
    source = "from manim import Scene\n\nclass Broken(Scene)\n    pass\n"  # missing ':'
    result = static_checks(_write(tmp_path, source), api_surface=_FAKE_SURFACE)

    assert result.ok is False
    assert result.phase == "parse"
    assert "syntax" in result.detail.lower()


def test_nonexistent_imported_symbol_fails_naming_it(tmp_path: Path) -> None:
    """`from manim import NotARealSymbol` fails naming the missing symbol (Req 2.2)."""
    source = (
        "from manim import Scene, NotARealSymbol\n\n\n"
        "class Explainer(Scene):\n"
        "    def construct(self):\n"
        "        pass\n"
    )
    result = static_checks(_write(tmp_path, source), api_surface=_FAKE_SURFACE)

    assert result.ok is False
    assert result.phase == "symbols"
    assert "NotARealSymbol" in result.detail
    assert result.missing_symbols == ("NotARealSymbol",)
    # A real symbol imported alongside it is NOT reported missing.
    assert "Scene" not in result.missing_symbols


def test_attribute_access_of_nonexistent_symbol_fails(tmp_path: Path) -> None:
    """`manim.NotAThing` attribute access fails naming it (Req 2.2)."""
    source = (
        "import manim\n\n\n"
        "class Explainer(manim.Scene):\n"
        "    def construct(self):\n"
        "        self.play(manim.NotAThing())\n"
    )
    result = static_checks(_write(tmp_path, source), api_surface=_FAKE_SURFACE)

    assert result.ok is False
    assert result.phase == "symbols"
    assert "NotAThing" in result.detail
    assert "NotAThing" in result.missing_symbols
    # `Scene`, referenced as manim.Scene, is in the surface and not reported.
    assert "Scene" not in result.missing_symbols


def test_aliased_import_attribute_access_is_checked(tmp_path: Path) -> None:
    """`import manim as m` then `m.NotAThing` is still checked (Req 2.2)."""
    source = (
        "import manim as m\n\n\n"
        "class Explainer(m.Scene):\n"
        "    def construct(self):\n"
        "        self.play(m.NotAThing())\n"
    )
    result = static_checks(_write(tmp_path, source), api_surface=_FAKE_SURFACE)

    assert result.ok is False
    assert result.phase == "symbols"
    assert result.missing_symbols == ("NotAThing",)


def test_star_import_is_tolerated(tmp_path: Path) -> None:
    """A star import cannot be checked symbol-by-symbol, so it is skipped (Req 2.2)."""
    source = (
        "from manim import *\n\n\n"
        "class Explainer(Scene):\n"
        "    def construct(self):\n"
        "        self.add(Text('hi'))\n"
    )
    result = static_checks(_write(tmp_path, source), api_surface=_FAKE_SURFACE)

    # Nothing from the star import is treated as a referenced manim symbol, so
    # the symbol check passes despite the bare `Scene`/`Text` names.
    assert result.ok is True
    assert result.phase == "ok"


def test_non_manim_imports_are_ignored(tmp_path: Path) -> None:
    """Symbols imported from other modules are not checked against manim (Req 2.2)."""
    source = (
        "from os import path\n"
        "from manim import Scene\n\n\n"
        "class Explainer(Scene):\n"
        "    def construct(self):\n"
        "        _ = path\n"
    )
    result = static_checks(_write(tmp_path, source), api_surface=_FAKE_SURFACE)

    assert result.ok is True
    assert "path" not in result.missing_symbols


def test_default_api_surface_uses_introspection(tmp_path: Path) -> None:
    """With no injected surface, the installed introspected API is used (Req 2.2, 3.1)."""
    # `Scene` exists in the real installed Manim 0.22.0 surface.
    assert "Scene" in introspect_manim_api()
    source = (
        "from manim import Scene\n\n\n"
        "class Explainer(Scene):\n"
        "    def construct(self):\n"
        "        pass\n"
    )
    result = static_checks(_write(tmp_path, source))

    assert result.ok is True
    assert result.phase == "ok"
