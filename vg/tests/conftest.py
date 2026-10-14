"""Shared pytest fixtures for the VG test suite.

A session-scoped autouse fixture guarantees the unit suite makes zero paid
external calls (Req 13.4, 13.5): it patches the OpenAI client constructor so
any attempt to construct a *real* client during the suite raises immediately,
failing the triggering test.

Both research (``OpenRouterLLMProvider``) and voice (``OpenRouterTTSProvider``)
build ``openai.OpenAI(...)`` in their ``__init__``. Patching the constructor
therefore catches any provider that is accidentally built without an injected
fake client, while the existing tests continue to pass because they either
inject a pre-built fake client (bypassing the real constructor) or build the
provider via ``__new__`` (skipping ``__init__`` entirely).

Opt-out: a test that legitimately needs to construct a real client can mark
itself with ``@pytest.mark.allow_openai`` to disable the guard for that test.
By default every test gets the guard.
"""
from __future__ import annotations

from unittest import mock

import openai
import pytest

# The genuine constructor, captured at import time BEFORE the session guard
# patches it. The opt-out marker reinstates this for tests that genuinely need
# a real client.
_REAL_OPENAI_INIT = openai.OpenAI.__init__

# The error raised whenever an un-faked OpenAI client is constructed during the
# unit suite. The message points the author at the fix: inject a fake client or
# build the provider without hitting the real constructor.
_GUARD_MESSAGE = (
    "Unmocked OpenAI client construction in unit tests: a real openai.OpenAI "
    "client was constructed, which would make a paid API call (Req 13.4, 13.5). "
    "Inject a fake client (e.g. OpenRouterLLMProvider(config, client=fake)) or "
    "mark the test @pytest.mark.allow_openai if a real client is genuinely "
    "required."
)


def pytest_configure(config: pytest.Config) -> None:
    """Register the opt-out marker so pytest does not warn about it."""
    config.addinivalue_line(
        "markers",
        "allow_openai: permit real openai.OpenAI client construction in this "
        "test (disables the no-unmocked-calls guard).",
    )


def _raise_on_real_client(*_args: object, **_kwargs: object) -> None:
    """Stand-in for ``openai.OpenAI.__init__`` that refuses to build a client."""
    raise RuntimeError(_GUARD_MESSAGE)


@pytest.fixture(scope="session", autouse=True)
def _forbid_unmocked_openai_calls():
    """Session-scoped guard: patch the OpenAI client constructor to raise.

    Patching ``openai.OpenAI.__init__`` means any real client construction
    anywhere in the suite raises :class:`RuntimeError`, so an unmocked external
    call fails the test instead of silently making a paid request (Req 13.5).

    A session-scoped fixture cannot use the function-scoped ``monkeypatch``
    fixture, so the patch is applied manually via ``mock.patch`` as a context
    manager and torn down when the session ends.
    """
    with mock.patch.object(
        openai.OpenAI,
        "__init__",
        _raise_on_real_client,
    ):
        yield


@pytest.fixture(autouse=True)
def _honor_allow_openai_marker(request: pytest.FixtureRequest):
    """Lift the guard for tests marked ``@pytest.mark.allow_openai``.

    The session guard patches ``openai.OpenAI.__init__`` for the whole run; a
    test that opts out needs the real constructor restored for its duration.
    This function-scoped fixture reinstates the genuine ``__init__`` captured at
    import time only while such a marked test runs; pytest restores the session
    guard automatically afterward.
    """
    if request.node.get_closest_marker("allow_openai") is None:
        yield
        return

    with mock.patch.object(openai.OpenAI, "__init__", _REAL_OPENAI_INIT):
        yield
