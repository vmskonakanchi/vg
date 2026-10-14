"""Property test for the static Manim symbol check.

Feature: engineering-video-generator, Property 5
Property 5: Static symbol check passes exactly when all referenced Manim
symbols exist.
Validates: Requirements 2.2

Req 2.2 requires that generated animation code use only API symbols present in
the installed Manim version. `static_checks` enforces the enforcement half of
this: for syntactically-valid code whose parse/compile stages succeed, the
symbol phase passes *if and only if* every referenced `manim` symbol exists in
the provided API surface.

The invariant exercised here is a strict biconditional:

    static_checks(path, api_surface).ok is True (phase == "ok")
        iff  {referenced manim symbols} ⊆ api_surface

When the referenced set is not a subset of the surface, the pass fails at the
``symbols`` phase and ``missing_symbols`` names exactly the referenced symbols
absent from the surface (as a sorted tuple). A ``from manim import *`` star
import is tolerated and contributes nothing to the check regardless of other
referenced names.

The symbol check is driven by an injected, fixed API surface so the test is
fully offline and independent of the installed Manim. Each generated source is
kept syntactically valid Python so parse/compile always pass and the test
isolates the symbol phase.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from vg.render_video import StaticCheckResult, static_checks

# --------------------------------------------------------------------------- #
# Fixed API surface + name pools
# --------------------------------------------------------------------------- #

# A small, stable surface standing in for the introspected installed-Manim API.
_SURFACE = frozenset(
    {"Scene", "Text", "Circle", "Square", "Create", "VGroup", "FadeIn", "Write"}
)

# Names guaranteed NOT to be in the surface. Kept disjoint from _SURFACE so a
# draw from here is always "missing".
_NOT_IN_SURFACE = (
    "NotReal1",
    "Bogus2",
    "DoesNotExist3",
    "Phantom4",
    "Imaginary5",
    "Absent6",
)

assert set(_NOT_IN_SURFACE).isdisjoint(_SURFACE)

_IN_SURFACE = sorted(_SURFACE)


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #


@st.composite
def _referenced_symbols(draw: st.DrawFn) -> frozenset[str]:
    """Draw a non-empty set mixing in-surface and definitely-missing names.

    Each half may be empty, but the union is forced non-empty so there is always
    at least one referenced symbol for the check to act on.
    """
    present = draw(
        st.sets(st.sampled_from(_IN_SURFACE), min_size=0, max_size=len(_IN_SURFACE))
    )
    missing = draw(
        st.sets(
            st.sampled_from(_NOT_IN_SURFACE),
            min_size=0,
            max_size=len(_NOT_IN_SURFACE),
        )
    )
    refs = present | missing
    if not refs:
        # Force at least one referenced symbol so the property is meaningful.
        refs = {draw(st.sampled_from(_IN_SURFACE + list(_NOT_IN_SURFACE)))}
    return frozenset(refs)


def _build_source(refs: frozenset[str], *, via_attribute: bool) -> str:
    """Build syntactically-valid animation.py referencing exactly ``refs``.

    ``via_attribute`` selects the referencing pattern:

    * ``False`` -> ``from manim import A, B`` (direct name imports).
    * ``True``  -> ``import manim`` + ``manim.A`` / ``manim.B`` attribute access
      inside a function body (so the names are referenced, not re-imported).

    Both patterns are what :func:`_collect_referenced_manim_symbols` resolves.
    """
    names = sorted(refs)
    if via_attribute:
        lines = ["import manim", "", "", "def build():"]
        if names:
            for name in names:
                lines.append(f"    _ = manim.{name}")
        else:  # pragma: no cover - refs is always non-empty here
            lines.append("    pass")
        return "\n".join(lines) + "\n"
    # Direct `from manim import ...`. The imported names being unused is fine;
    # the source stays valid Python.
    imported = ", ".join(names)
    return f"from manim import {imported}\n"


def _write(tmp_path: Path, source: str) -> Path:
    path = tmp_path / "animation.py"
    path.write_text(source, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Property 5
# --------------------------------------------------------------------------- #


@settings(max_examples=200, deadline=None)
@given(refs=_referenced_symbols(), via_attribute=st.booleans())
def test_symbol_check_passes_iff_all_referenced_symbols_exist(
    refs: frozenset[str],
    via_attribute: bool,
) -> None:
    """Feature: engineering-video-generator, Property 5.

    For syntactically-valid generated code, ``static_checks`` passes the symbol
    phase IF AND ONLY IF every referenced manim symbol is in the surface
    (Req 2.2). On failure, phase is ``symbols`` and ``missing_symbols`` names
    exactly the referenced names absent from the surface (sorted tuple).
    """
    source = _build_source(refs, via_attribute=via_attribute)
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(Path(tmp), source)
        result = static_checks(path, api_surface=_SURFACE)

    assert isinstance(result, StaticCheckResult)

    is_subset = refs <= _SURFACE
    expected_missing = tuple(sorted(refs - _SURFACE))

    # Biconditional: pass iff referenced ⊆ surface.
    assert result.ok is is_subset

    if is_subset:
        assert result.phase == "ok"
        assert result.missing_symbols == ()
    else:
        assert result.phase == "symbols"
        # missing_symbols is exactly the sorted missing names.
        assert result.missing_symbols == expected_missing
        # The detail names every missing symbol.
        for name in expected_missing:
            assert name in result.detail


@settings(max_examples=100, deadline=None)
@given(refs=st.sets(st.sampled_from(_IN_SURFACE), min_size=1), via_attribute=st.booleans())
def test_all_in_surface_passes(
    refs: set[str],
    via_attribute: bool,
) -> None:
    """Feature: engineering-video-generator, Property 5.

    When every referenced symbol is in the surface, the pass succeeds at the
    ``ok`` phase with no missing symbols (Req 2.2).
    """
    source = _build_source(frozenset(refs), via_attribute=via_attribute)
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(Path(tmp), source)
        result = static_checks(path, api_surface=_SURFACE)

    assert result.ok is True
    assert result.phase == "ok"
    assert result.missing_symbols == ()


@settings(max_examples=100, deadline=None)
@given(extra=st.sets(st.sampled_from(_IN_SURFACE + list(_NOT_IN_SURFACE)), max_size=4))
def test_star_import_is_tolerated(
    extra: set[str],
) -> None:
    """Feature: engineering-video-generator, Property 5.

    ``from manim import *`` cannot be checked symbol-by-symbol, so it is
    tolerated and contributes nothing to the check. A source that star-imports
    and additionally references only in-surface names via that star import
    still passes (Req 2.2).
    """
    # The star import itself is skipped by the collector. We only add usages
    # that rely on the star-imported names (bare Name usage, which the collector
    # does not treat as a referenced manim symbol), so the pass must succeed
    # regardless of whether `extra` contains missing-pool names.
    lines = ["from manim import *", "", "", "def build():"]
    if extra:
        for name in sorted(extra):
            lines.append(f"    _ = {name}")
    else:
        lines.append("    pass")
    source = "\n".join(lines) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(Path(tmp), source)
        result = static_checks(path, api_surface=_SURFACE)

    assert result.ok is True
    assert result.phase == "ok"
    assert result.missing_symbols == ()
