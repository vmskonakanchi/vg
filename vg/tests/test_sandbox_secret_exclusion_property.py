"""Property test for sandbox secret exclusion.

Feature: engineering-video-generator, Property 8
Property 8: The sandbox environment never carries secrets.
Validates: Requirements 3.7

Req 3.7 (Requirement 3, acceptance criterion 7): while executing generated
animation code, the Render_Module runs the Sandbox WITHOUT API keys or secrets.
``build_scrubbed_env`` enforces this by constructing the child environment FROM
SCRATCH out of an explicit allowlist (:data:`_ENV_ALLOWLIST`), so no variable
the caller did not deliberately allow can survive — in particular
``OPENROUTER_API_KEY`` and anything else secret.

The invariant exercised here, over an arbitrary ``source_env`` that mixes
allowlisted keys with arbitrary secret-looking keys/values, is threefold:

1. KEY CONTAINMENT: every key in the result is a member of ``_ENV_ALLOWLIST``.
   Equivalently, no non-allowlisted key (notably ``OPENROUTER_API_KEY`` and any
   randomly generated secret key) survives into the scrubbed env.

2. VALUE NON-LEAKAGE: a secret must not leak through an *unexpected* key either.
   Every value in the result is either the sane fallback ``PATH`` or a value the
   source attached to an *allowlisted* key. Phrased as a set relation:

       set(result.values()) ⊆ {_FALLBACK_PATH} ∪ {source[k] for k in allowlist ∩ source}

   This is the robust formulation requested: it avoids false negatives from a
   secret value that, by coincidence, equals an allowlisted key's value. We make
   coincidences impossible by construction — secret VALUES are drawn with a
   distinctive ``"SECRET::"`` prefix and allowlisted VALUES with a disjoint
   ``"allowed::"`` prefix (and the always-present ``OPENROUTER_API_KEY`` carries
   a unique sentinel). So the subset check is both sound and tight: any leaked
   secret value would land outside the allowed-value set and fail the assertion.

3. PATH GUARANTEE: ``PATH`` is always present in the result, falling back to
   ``_FALLBACK_PATH`` when the source supplied none, so FFmpeg/ffprobe stay
   discoverable for the render.
"""
from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from vg.render_video import _ENV_ALLOWLIST, _FALLBACK_PATH, build_scrubbed_env

# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #

_ALLOWLIST = set(_ENV_ALLOWLIST)

# A distinctive, unmistakable value for the credential every real deployment
# carries. If this ever appears in the scrubbed env the leak is obvious.
_OPENROUTER_SENTINEL = "SECRET::openrouter-api-key-sk-live-DO-NOT-LEAK"

# Values the source attaches to ALLOWLISTED keys. Prefixed so they live in a
# namespace disjoint from secret values (see module docstring, point 2).
_ALLOWED_VALUES = st.text(min_size=0, max_size=40).map(lambda s: "allowed::" + s)

# Secret VALUES attached to NON-allowlisted keys. The "SECRET::" prefix keeps
# them disjoint from allowed values so a leak can never be masked by a
# coincidental value collision.
_SECRET_VALUES = st.text(min_size=0, max_size=40).map(lambda s: "SECRET::" + s)

# Arbitrary NON-allowlisted (i.e. secret-looking) key names. Filtered so a
# generated key can never accidentally be an allowlisted one.
_SECRET_KEYS = (
    st.text(
        alphabet=st.characters(min_codepoint=33, max_codepoint=126),
        min_size=1,
        max_size=24,
    )
    .filter(lambda k: k not in _ALLOWLIST)
)


@st.composite
def _mixed_source_env(draw: st.DrawFn) -> dict[str, str]:
    """A source env mixing a random subset of allowlisted keys with secrets.

    - A random subset of ``_ENV_ALLOWLIST`` keys, each with an ``allowed::``
      value (so some runs omit PATH, exercising the fallback).
    - An always-present ``OPENROUTER_API_KEY`` carrying the sentinel secret.
    - A random map of arbitrary non-allowlisted keys to ``SECRET::`` values.
    """
    source: dict[str, str] = {}

    # Random subset of allowlisted keys with arbitrary (namespaced) values.
    chosen_allowed = draw(
        st.lists(st.sampled_from(sorted(_ALLOWLIST)), unique=True, max_size=len(_ALLOWLIST))
    )
    for key in chosen_allowed:
        source[key] = draw(_ALLOWED_VALUES)

    # Arbitrary secret keys -> secret values.
    secrets = draw(st.dictionaries(_SECRET_KEYS, _SECRET_VALUES, max_size=8))
    source.update(secrets)

    # The credential is always present in a real environment.
    source["OPENROUTER_API_KEY"] = _OPENROUTER_SENTINEL

    return source


# --------------------------------------------------------------------------- #
# Property 8
# --------------------------------------------------------------------------- #


@settings(max_examples=200)
@given(source=_mixed_source_env())
def test_scrubbed_env_never_carries_secrets(source: dict[str, str]) -> None:
    """Feature: engineering-video-generator, Property 8.

    For an arbitrary source environment mixing allowlisted keys with secret
    keys/values, ``build_scrubbed_env`` yields a mapping that (1) has only
    allowlisted keys, (2) leaks no secret value through any key, and (3) always
    exposes a PATH (Req 3.7).
    """
    result = build_scrubbed_env(source)

    # 1. KEY CONTAINMENT: every surviving key is allowlisted; no secret key
    #    (OPENROUTER_API_KEY and every generated secret key) survives.
    assert set(result).issubset(_ALLOWLIST)
    assert "OPENROUTER_API_KEY" not in result
    for key in source:
        if key not in _ALLOWLIST:
            assert key not in result

    # 2. VALUE NON-LEAKAGE: result values come only from allowlisted source
    #    entries or the fallback PATH — never from a secret entry. Because
    #    secret values live in the disjoint "SECRET::" namespace, the sentinel
    #    and every generated secret value are provably absent.
    allowed_source_values = {
        source[key] for key in _ALLOWLIST if key in source
    }
    permitted_values = allowed_source_values | {_FALLBACK_PATH}
    assert set(result.values()).issubset(permitted_values)

    secret_values = {v for k, v in source.items() if k not in _ALLOWLIST}
    for value in result.values():
        assert value not in secret_values
    assert _OPENROUTER_SENTINEL not in result.values()

    # 3. PATH GUARANTEE: a PATH is always present; it falls back to the sane
    #    default when the source supplied none.
    assert result.get("PATH")
    if "PATH" not in source:
        assert result["PATH"] == _FALLBACK_PATH


def test_empty_source_yields_fallback_path_only() -> None:
    """Feature: engineering-video-generator, Property 8.

    With an empty source environment the scrubbed env is exactly the fallback
    PATH — no key, and in particular no secret, is invented (Req 3.7).
    """
    result = build_scrubbed_env({})
    assert result == {"PATH": _FALLBACK_PATH}


def test_openrouter_key_is_excluded_even_when_sole_entry() -> None:
    """Feature: engineering-video-generator, Property 8.

    A source containing only the credential produces an env with no credential
    and just the fallback PATH (Req 3.7).
    """
    result = build_scrubbed_env({"OPENROUTER_API_KEY": _OPENROUTER_SENTINEL})
    assert "OPENROUTER_API_KEY" not in result
    assert _OPENROUTER_SENTINEL not in result.values()
    assert result == {"PATH": _FALLBACK_PATH}
