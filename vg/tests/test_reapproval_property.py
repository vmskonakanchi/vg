"""Property test for re-approval on change.

Feature: engineering-video-generator, Property 19
Property 19: Re-approval is required exactly when approved content changes.
Validates: Requirements 7.9

Requirement 7.9: if a regenerated artifact CHANGES content that was previously
approved, the CLI requests approval AGAIN for the affected content before
proceeding; if the regenerated content is UNCHANGED from the previously
approved version, re-approval is SKIPPED.

The invariant exercised here is the BICONDITIONAL at the heart of Req 7.9:

    re-approval required  <=>  content changed

concretely, for the pure decision helpers in ``vg.main``:

- ``requires_reapproval(previous, new)`` returns ``True`` IF AND ONLY IF ``new``
  differs from ``previous`` compared byte-for-byte (via sha256). ``str`` inputs
  are compared via their UTF-8 encoding, so a ``str`` and the equivalent
  ``bytes`` are "unchanged". ``previous is None`` (no prior snapshot) always
  requires re-approval.
- ``content_changed(path, previous_hash)`` is the file/hash counterpart: after
  rewriting a file with ``new`` bytes it reports ``changed == (new != previous)``
  and returns the current ``hash_file(path)`` digest; ``previous_hash is None``
  is always ``changed``.

Both helpers must agree with each other and with the raw byte comparison, so
the same content yields the same re-approval decision whether decided in memory
or from an on-disk snapshot.

Generators mix ``st.binary()`` and ``st.text()`` and deliberately force a good
fraction of EQUAL (unchanged) cases -- including ``str`` vs its own UTF-8 bytes
-- so both arms of the biconditional are exercised. Each file-based example
writes into its own temporary directory.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from vg.main import content_changed, hash_bytes, hash_file, requires_reapproval

# --------------------------------------------------------------------------- #
# Strategies
# --------------------------------------------------------------------------- #

# Content is either raw bytes or text (text is compared via its UTF-8 bytes).
# Text spans a wide Unicode range so multi-byte / astral-plane codepoints are
# exercised in the str-vs-bytes equivalence checks. Lone surrogates (category
# "Cs", U+D800-U+DFFF) are EXCLUDED because they are not encodable to UTF-8 --
# ``str.encode("utf-8")`` raises UnicodeEncodeError on them -- and the property
# under test (str/bytes equivalence via UTF-8) is only defined for strings that
# have a UTF-8 encoding. Excluding "Cs" removes only unencodable noise and keeps
# the full multi-byte / astral-plane range (and the changed/unchanged arms)
# intact, so Property 19 is unchanged.
_BYTES = st.binary(max_size=64)
_TEXT = st.text(
    alphabet=st.characters(
        min_codepoint=1,
        max_codepoint=0x10FFFF,
        blacklist_categories=("Cs",),  # drop lone surrogates: not UTF-8 encodable
    ),
    max_size=48,
)
_CONTENT = st.one_of(_BYTES, _TEXT)


def _as_bytes(value: bytes | str) -> bytes:
    """The byte view used for the ground-truth comparison (UTF-8 for str)."""
    return value.encode("utf-8") if isinstance(value, str) else value


@st.composite
def _pair(draw: st.DrawFn) -> tuple[bytes | str, bytes | str]:
    """A (previous, new) pair biased to include many EQUAL cases.

    With probability ~1/3 the pair is forced equal in one of three equivalent
    forms (identical bytes, identical str, or a str paired with its own UTF-8
    bytes), guaranteeing the "unchanged -> no re-approval" arm is hit often.
    Otherwise both sides are drawn independently (usually, but not always,
    differing), covering the "changed -> re-approval" arm.
    """
    kind = draw(st.integers(min_value=0, max_value=3))
    if kind == 0:
        value = draw(_CONTENT)
        return value, value  # identical bytes or identical str
    if kind == 1:
        text = draw(_TEXT)
        return text, text.encode("utf-8")  # str vs its own UTF-8 bytes
    if kind == 2:
        text = draw(_TEXT)
        return text.encode("utf-8"), text  # UTF-8 bytes vs the str
    return draw(_CONTENT), draw(_CONTENT)  # independent (usually differing)


# --------------------------------------------------------------------------- #
# Property 19
# --------------------------------------------------------------------------- #


@settings(max_examples=200)
@given(pair=_pair())
def test_reapproval_iff_content_changed(pair: tuple[bytes | str, bytes | str]) -> None:
    """Feature: engineering-video-generator, Property 19.

    In-memory biconditional (Req 7.9): ``requires_reapproval(previous, new)`` is
    ``True`` if and only if the content changed, where "changed" means the two
    differ when compared byte-for-byte (``str`` via its UTF-8 encoding).
    """
    previous, new = pair
    changed = _as_bytes(previous) != _as_bytes(new)

    assert requires_reapproval(previous, new) is changed
    # Equal content -> re-approval skipped; differing content -> required.
    if not changed:
        assert requires_reapproval(previous, new) is False
    else:
        assert requires_reapproval(previous, new) is True


@settings(max_examples=200)
@given(new=_CONTENT)
def test_no_previous_snapshot_always_requires_reapproval(new: bytes | str) -> None:
    """Feature: engineering-video-generator, Property 19.

    With no prior approved snapshot (``previous is None``), approval is always
    required regardless of the new content (documented no-prior-snapshot
    contract, Req 7.9).
    """
    assert requires_reapproval(None, new) is True


@settings(
    max_examples=200,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(previous=_BYTES, new=_BYTES)
def test_content_changed_matches_byte_comparison(previous: bytes, new: bytes) -> None:
    """Feature: engineering-video-generator, Property 19.

    File/hash counterpart of the biconditional (Req 7.9): snapshot the hash of a
    file holding ``previous`` bytes, rewrite it with ``new`` bytes, and
    ``content_changed(path, snapshot)`` reports ``changed == (new != previous)``
    and returns the current ``hash_file(path)`` digest. ``previous_hash is None``
    is always ``changed``. The decision agrees with ``requires_reapproval`` on
    the same contents, so in-memory and on-disk paths never disagree.
    """
    changed_expected = new != previous

    # A fresh per-example temp dir so each file write is isolated.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "artifact.bin"

        # Snapshot the "approved" content.
        path.write_bytes(previous)
        snapshot = hash_file(path)
        assert snapshot == hash_bytes(previous)

        # REVISE/REGENERATE cycle rewrites the artifact.
        path.write_bytes(new)
        changed, new_hash = content_changed(path, snapshot)

        # changed is True iff the bytes actually differ (Req 7.9).
        assert changed is changed_expected
        # The returned digest is the current file hash, ready to re-snapshot.
        assert new_hash == hash_file(path)
        assert new_hash == hash_bytes(new)

        # No prior snapshot -> always changed.
        no_prev_changed, no_prev_hash = content_changed(path, None)
        assert no_prev_changed is True
        assert no_prev_hash == new_hash

    # Consistency: the file-based decision matches the in-memory helper for the
    # same contents, so re-approval is required in exactly the same situations.
    assert requires_reapproval(previous, new) is changed_expected
    assert requires_reapproval(previous, new) is changed
