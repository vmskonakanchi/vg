"""Property test for secret redaction (Req 11.5).

Property 18: Secrets never appear in log output.
Tag: Feature: engineering-video-generator, Property 18

Validates: Requirements 11.5 - the VG excludes secret values from all output by
substituting a fixed redaction marker. Here we exercise both redaction surfaces
built in models.py:
  * Config.__repr__ / __str__ replace SecretStr fields with REDACTION_MARKER.
  * SecretRedactingFilter replaces known secret substrings in log records.
"""
import logging

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from vg.models import REDACTION_MARKER, Config, SecretRedactingFilter


def _make_config(secret: str) -> Config:
    """Build a Config with the given secret, bypassing the real .env file."""
    return Config(
        _env_file=None,                      # never read the developer's real .env
        openrouter_api_key=secret,           # the secret under test (Req 11.5)
        llm_model="test-model:online",       # required field
        tts_provider="test-tts",             # required field
        tts_model="test-tts-model",          # required field
        tts_voice="test-voice",              # required field
    )


# Arbitrary secret values shaped like real API keys. We build each secret from a
# distinctive, unlikely-to-collide prefix plus an arbitrary suffix. The property
# "the raw secret never appears in output" is only well-defined for a secret that
# is not itself a substring of legitimately-shown, non-secret text (e.g. a bare
# "0" occurs inside render_width=1920) or of the fixed marker (e.g. "A" occurs in
# "***REDACTED***"). Constraining to key-shaped tokens keeps the generator in the
# meaningful input space while still ranging over arbitrary secret bodies.
_SECRET_PREFIX = "sk-vgtest-"  # distinctive sentinel, not a substring of any shown field

_secret_bodies = st.text(
    alphabet=st.characters(
        min_codepoint=0x20,
        max_codepoint=0x10FFFF,
        blacklist_categories=("Cs",),  # drop lone surrogates (not valid in str ops)
    ),
    min_size=1,
    max_size=200,
)


def _secret_from_body(body: str) -> str:
    return _SECRET_PREFIX + body


_secrets = _secret_bodies.map(_secret_from_body).filter(
    lambda s: s.strip() != ""
    and s != REDACTION_MARKER
    and REDACTION_MARKER not in s        # a secret containing the marker is undetectable
    and _SECRET_PREFIX not in REDACTION_MARKER
)


@settings(max_examples=200)
@given(secret=_secrets)
def test_config_repr_and_str_redact_secret(secret: str) -> None:
    """Feature: engineering-video-generator, Property 18.

    repr(config) and str(config) never leak the raw secret and always show the
    redaction marker in its place (Req 11.5).
    """
    assume(secret.strip() != "" and REDACTION_MARKER not in secret)

    config = _make_config(secret)

    rendered_repr = repr(config)
    rendered_str = str(config)

    # The raw secret must never surface in either rendering.
    assert secret not in rendered_repr
    assert secret not in rendered_str
    # The fixed marker stands in for the redacted secret field.
    assert REDACTION_MARKER in rendered_repr
    assert REDACTION_MARKER in rendered_str
    # Sanity: the underlying value is still retrievable for real use.
    assert config.openrouter_api_key.get_secret_value() == secret


@settings(max_examples=200)
@given(secret=_secrets)
def test_filter_redacts_secret_in_log_output(secret: str) -> None:
    """Feature: engineering-video-generator, Property 18.

    A log record whose message embeds the secret is rewritten by
    SecretRedactingFilter so the formatted output carries the marker, not the
    raw secret (Req 11.5).
    """
    assume(secret.strip() != "" and REDACTION_MARKER not in secret)

    log_filter = SecretRedactingFilter(secrets=[secret])
    formatter = logging.Formatter("%(message)s")

    record = logging.LogRecord(
        name="vg.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="connecting with key %s to provider",
        args=(secret,),
        exc_info=None,
    )

    # Filter returns True (keep record) and rewrites the message in place.
    assert log_filter.filter(record) is True

    formatted = formatter.format(record)

    # The emitted/formatted record must not contain the raw secret...
    assert secret not in formatted
    # ...but must contain the fixed redaction marker in its place.
    assert REDACTION_MARKER in formatted
