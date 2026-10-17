"""Property 17: Config bounds and required-value validation gate every paid call.

Tag: Feature: engineering-video-generator, Property 17
Validates: Requirements 11.3, 11.4

For any configuration, validation passes only when `api_timeout_s` is within
1-600 and `retry_limit` is within 0-10 and every required stage value is present
and non-empty; otherwise it stops, names every offending or missing value, and
makes no paid API call.

The Config model is a pydantic_settings BaseSettings that reads from env/.env.
To test in isolation every Config is constructed with explicit kwargs and with
`_env_file=None` so the real `.env` is never read.
"""
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from vg.models import (
    _STAGE_REQUIRED_FIELDS,
    Config,
    ConfigError,
)

# Bound limits declared on the Config fields (Req 11.4).
TIMEOUT_MIN, TIMEOUT_MAX = 1, 600
RETRY_MIN, RETRY_MAX = 0, 10

# A fully-valid baseline of required string/secret values. Individual tests
# override specific entries to exercise the behaviour under test.
VALID_BASE: dict[str, str] = {
    "openrouter_api_key": "sk-test-key",
    "llm_model": "some-model:online",
    "research_provider": "openrouter-web",
    "tts_provider": "some-tts",
    "tts_model": "some-tts-model",
    "tts_voice": "some-voice",
    "thumbnail_model": "some-thumbnail-model",
}


def _make_config(**overrides) -> Config:
    """Construct a Config from explicit kwargs, never touching the real .env."""
    kwargs = {**VALID_BASE, **overrides}
    return Config(_env_file=None, **kwargs)


# ---------------------------------------------------------------------------
# Req 11.4 - numeric bounds for api_timeout_s and retry_limit
# ---------------------------------------------------------------------------

# In-range strategies: every value here must be accepted.
_in_range_timeout = st.integers(min_value=TIMEOUT_MIN, max_value=TIMEOUT_MAX)
_in_range_retry = st.integers(min_value=RETRY_MIN, max_value=RETRY_MAX)

# Out-of-range strategies: every value here must be rejected and the offending
# field named. Cover both below-minimum and above-maximum.
_out_of_range_timeout = st.one_of(
    st.integers(max_value=TIMEOUT_MIN - 1),
    st.integers(min_value=TIMEOUT_MAX + 1),
)
_out_of_range_retry = st.one_of(
    st.integers(max_value=RETRY_MIN - 1),
    st.integers(min_value=RETRY_MAX + 1),
)


@settings(max_examples=200)
@given(timeout=_in_range_timeout, retry=_in_range_retry)
def test_in_range_bounds_are_accepted(timeout: int, retry: int) -> None:
    """In-range api_timeout_s and retry_limit are accepted (Req 11.4)."""
    config = _make_config(api_timeout_s=timeout, retry_limit=retry)
    assert config.api_timeout_s == timeout
    assert config.retry_limit == retry


@settings(max_examples=200)
@given(timeout=_out_of_range_timeout, retry=_in_range_retry)
def test_out_of_range_timeout_is_rejected_by_name(timeout: int, retry: int) -> None:
    """Out-of-range api_timeout_s is rejected and the field is named (Req 11.4)."""
    try:
        _make_config(api_timeout_s=timeout, retry_limit=retry)
    except ValidationError as exc:
        offending = {loc for err in exc.errors() for loc in err["loc"]}
        assert "api_timeout_s" in offending
        assert "api_timeout_s" in str(exc)
    else:
        raise AssertionError(
            f"out-of-range api_timeout_s={timeout} was accepted but must be rejected"
        )


@settings(max_examples=200)
@given(timeout=_in_range_timeout, retry=_out_of_range_retry)
def test_out_of_range_retry_is_rejected_by_name(timeout: int, retry: int) -> None:
    """Out-of-range retry_limit is rejected and the field is named (Req 11.4)."""
    try:
        _make_config(api_timeout_s=timeout, retry_limit=retry)
    except ValidationError as exc:
        offending = {loc for err in exc.errors() for loc in err["loc"]}
        assert "retry_limit" in offending
        assert "retry_limit" in str(exc)
    else:
        raise AssertionError(
            f"out-of-range retry_limit={retry} was accepted but must be rejected"
        )


@settings(max_examples=200)
@given(timeout=_out_of_range_timeout, retry=_out_of_range_retry)
def test_both_out_of_range_names_every_offending_field(timeout: int, retry: int) -> None:
    """When both bounds are violated, both offending fields are named (Req 11.4)."""
    try:
        _make_config(api_timeout_s=timeout, retry_limit=retry)
    except ValidationError as exc:
        offending = {loc for err in exc.errors() for loc in err["loc"]}
        assert {"api_timeout_s", "retry_limit"} <= offending
    else:
        raise AssertionError(
            "both out-of-range bounds were accepted but must be rejected"
        )


# ---------------------------------------------------------------------------
# Req 11.3 - required-stage validation reports exactly the missing/empty names
# ---------------------------------------------------------------------------

# Only stages that actually gate on required fields are relevant here; a stage
# with no required values (e.g. "assembly", which makes no paid call) has
# nothing to blank, so it is excluded to keep the strategy non-empty.
_STAGES = sorted(stage for stage, fields in _STAGE_REQUIRED_FIELDS.items() if fields)
# Empty-ish values that must all be treated as "missing" for a required field.
_blank_values = st.sampled_from(["", " ", "   ", "\t", "\n", "  \t\n "])


@st.composite
def _stage_and_blanked(draw):
    """Pick a stage and a subset of its required fields to blank out."""
    stage = draw(st.sampled_from(_STAGES))
    required = _STAGE_REQUIRED_FIELDS[stage]
    # Choose which required fields to blank (possibly none, possibly all).
    to_blank = draw(
        st.lists(st.sampled_from(required), unique=True, max_size=len(required))
    )
    # Assign an independent blank value to each field we are blanking.
    blanks = {name: draw(_blank_values) for name in to_blank}
    return stage, blanks


@settings(max_examples=200)
@given(data=_stage_and_blanked())
def test_missing_required_reports_exactly_blanked_fields(data) -> None:
    """missing_required names exactly the blanked required values (Req 11.3)."""
    stage, blanks = data
    config = _make_config(**blanks)
    reported = set(config.missing_required(stage))
    assert reported == set(blanks)


@settings(max_examples=200)
@given(data=_stage_and_blanked())
def test_validate_stage_gates_on_missing_values(data) -> None:
    """validate_stage stops and names every missing value, else passes (Req 11.3)."""
    stage, blanks = data
    config = _make_config(**blanks)
    if blanks:
        try:
            config.validate_stage(stage)
        except ConfigError as exc:
            message = str(exc)
            for name in blanks:
                assert name in message
        else:
            raise AssertionError(
                f"validate_stage({stage!r}) passed despite missing {sorted(blanks)}"
            )
    else:
        # No required value blanked for this stage: validation must pass.
        config.validate_stage(stage)
