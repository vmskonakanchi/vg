"""Unit tests for re-approval-on-change detection (Req 7.9).

Validates: Requirements 7.9

Req 7.9: if a regenerated artifact changes content that was previously
approved, the CLI requests approval again for the affected content before
proceeding; if the regenerated content is UNCHANGED from the previously
approved version, re-approval is skipped.

These tests cover the pure decision helpers in `vg.main`:

- `requires_reapproval(previous, new)` -> True iff content DIFFERS; False when
  byte-for-byte identical; True when there is no prior snapshot.
- `content_changed(path, previous_hash)` -> `(changed, new_hash)` for the
  path/hash-based snapshot the orchestrator uses after a REVISE/REGENERATE cycle.
- `hash_bytes` / `hash_file` snapshot helpers.
"""
import hashlib
from pathlib import Path

from vg.main import content_changed, hash_bytes, hash_file, requires_reapproval


# --------------------------------------------------------------------------- #
# requires_reapproval: identical content -> no re-approval (False)
# --------------------------------------------------------------------------- #


def test_identical_bytes_skip_reapproval():
    """Byte-for-byte identical content needs no re-approval (Req 7.9)."""
    content = b"approved animation code\n"
    assert requires_reapproval(content, content) is False


def test_identical_str_skip_reapproval():
    """Identical str content needs no re-approval (Req 7.9)."""
    content = "verbatim narration text"
    assert requires_reapproval(content, content) is False


def test_str_and_equivalent_bytes_are_identical():
    """A str and its UTF-8 bytes compare equal, so no re-approval (Req 7.9)."""
    text = "narration with unicode: café — résumé"
    assert requires_reapproval(text, text.encode("utf-8")) is False
    assert requires_reapproval(text.encode("utf-8"), text) is False


# --------------------------------------------------------------------------- #
# requires_reapproval: changed content -> re-approval required (True)
# --------------------------------------------------------------------------- #


def test_changed_bytes_require_reapproval():
    """Differing content requires re-approval (Req 7.9)."""
    previous = b"approved animation code\n"
    regenerated = b"regenerated animation code (edited)\n"
    assert requires_reapproval(previous, regenerated) is True


def test_single_byte_change_requires_reapproval():
    """Even a one-character difference requires re-approval (Req 7.9)."""
    assert requires_reapproval("Scene 1: intro", "Scene 1: Intro") is True


def test_no_previous_snapshot_requires_reapproval():
    """With no prior approved snapshot, approval is required (documented contract)."""
    assert requires_reapproval(None, b"brand new content") is True
    assert requires_reapproval(None, "brand new content") is True


# --------------------------------------------------------------------------- #
# hash helpers
# --------------------------------------------------------------------------- #


def test_hash_bytes_matches_hashlib_sha256():
    """hash_bytes is the sha256 hex digest, with str encoded as UTF-8."""
    assert hash_bytes(b"abc") == hashlib.sha256(b"abc").hexdigest()
    assert hash_bytes("abc") == hashlib.sha256(b"abc").hexdigest()


def test_hash_file_matches_hash_bytes(tmp_path: Path):
    """Hashing a file equals hashing its raw bytes (Req 7.9)."""
    path = tmp_path / "video_silent.mp4"
    data = b"\x00\x01\x02binary media payload" * 1000
    path.write_bytes(data)
    assert hash_file(path) == hash_bytes(data)


# --------------------------------------------------------------------------- #
# content_changed: snapshot a file hash, detect change after a rewrite
# --------------------------------------------------------------------------- #


def test_content_changed_detects_change_after_rewrite(tmp_path: Path):
    """A regenerated file that differs from the approved snapshot -> changed (Req 7.9)."""
    path = tmp_path / "animation.py"
    path.write_text("from manim import Scene  # approved\n")
    # Orchestrator snapshots the approved content at approval time.
    approved_hash = hash_file(path)

    # REVISE/REGENERATE cycle rewrites the artifact with different content.
    path.write_text("from manim import Scene  # regenerated, changed\n")
    changed, new_hash = content_changed(path, approved_hash)

    assert changed is True                      # differs -> re-approval required (Req 7.9)
    assert new_hash != approved_hash
    assert new_hash == hash_file(path)          # returns the current digest to re-snapshot


def test_content_changed_unchanged_rewrite_skips_reapproval(tmp_path: Path):
    """Rewriting a file with identical bytes -> unchanged, re-approval skipped (Req 7.9)."""
    path = tmp_path / "voiceover.wav"
    data = b"RIFF....WAVE fake audio bytes"
    path.write_bytes(data)
    approved_hash = hash_file(path)

    # Regeneration produced byte-for-byte identical content.
    path.write_bytes(data)
    changed, new_hash = content_changed(path, approved_hash)

    assert changed is False                     # identical -> skip re-approval (Req 7.9)
    assert new_hash == approved_hash


def test_content_changed_no_previous_hash_is_changed(tmp_path: Path):
    """No approved snapshot yet -> treated as changed, consistent with requires_reapproval."""
    path = tmp_path / "script.json"
    path.write_text('{"scenes": []}')
    changed, new_hash = content_changed(path, None)
    assert changed is True
    assert new_hash == hash_file(path)
