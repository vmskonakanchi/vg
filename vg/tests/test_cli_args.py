"""Unit tests for the CLI argparse command surface and argument validation.

Feature: engineering-video-generator, task 14.1
Validates: Requirements 7.1, 7.2, 7.3

These tests cover ONLY the command surface and argument validation added by
task 14.1:

- The four commands exist and route to the matching ``run_*`` entry point
  (Req 7.1).
- ``produce``/``research`` require a non-empty ``--topic``; ``render``/``voice``
  require a non-empty ``--job-id``. Missing, empty, and whitespace-only values
  are all rejected (Req 7.2).
- An unknown command is rejected (Req 7.1).
- On a rejected argument the ``run_*`` dispatch is NEVER reached, so no job work
  (and hence no Job_Directory) is started (Req 7.2). This is asserted by spying
  on the ``run_*`` functions and confirming they were not called.

argparse reports bad/missing arguments and unknown commands via
``parser.error``, which raises ``SystemExit(2)``; these tests assert that
exit via ``pytest.raises(SystemExit)``.

The run_* orchestration bodies are stubs at this task (they raise
NotImplementedError); the full pipelines are tasks 14.3/14.4 and dry-run/
ordering is 14.2, so those are intentionally not exercised here.
"""
from __future__ import annotations

import pytest

import vg.main as main


# --------------------------------------------------------------------------- #
# import + parser sanity (Req 7.1)
# --------------------------------------------------------------------------- #


def test_module_imports_and_exposes_cli_surface() -> None:
    """``import vg.main`` works and exposes the parser + run_* entry points."""
    assert callable(main.build_parser)
    assert callable(main.main)
    for name in ("run_produce", "run_research", "run_render", "run_voice", "run_assemble", "run_thumbnail", "run_description"):
        assert callable(getattr(main, name))


def test_build_parser_exposes_all_commands() -> None:
    """The parser defines produce/research/render/voice/assemble (Req 7.1)."""
    parser = main.build_parser()
    # The single sub-parsers action holds the registered command choices.
    choices: set[str] = set()
    for action in parser._actions:  # noqa: SLF001 - introspection in a test
        if hasattr(action, "choices") and action.choices:
            choices.update(action.choices)
    assert {"produce", "research", "render", "voice", "assemble"} <= choices


# --------------------------------------------------------------------------- #
# dispatch spies: valid args reach the matching run_* (Req 7.1)
# --------------------------------------------------------------------------- #


@pytest.fixture
def spies(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    """Replace every run_* with a spy that records its single argument.

    Returns a dict mapping command name -> list of recorded argument values, so
    a test can assert both WHETHER a run_* was reached and WITH WHAT value.
    """
    recorded: dict[str, list] = {
        "produce": [], "research": [], "render": [], "voice": [], "assemble": [],
    }

    def make(name: str):
        # main() dispatches run_*(value, config): the spy records the value and
        # accepts (and ignores) the config argument.
        def spy(value: str, config: object) -> int:
            recorded[name].append(value)
            return 0

        return spy

    monkeypatch.setattr(main, "run_produce", make("produce"))
    monkeypatch.setattr(main, "run_research", make("research"))
    monkeypatch.setattr(main, "run_render", make("render"))
    monkeypatch.setattr(main, "run_voice", make("voice"))
    monkeypatch.setattr(main, "run_assemble", make("assemble"))
    return recorded


@pytest.mark.parametrize(
    "command, flag, value",
    [
        ("produce", "--topic", "TCP congestion control"),
        ("research", "--topic", "TLS handshake"),
        ("render", "--job-id", "20250514T101233Z-tcp"),
        ("voice", "--job-id", "20250514T101233Z-tls"),
        ("assemble", "--job-id", "20250514T101233Z-mux"),
    ],
)
def test_valid_command_dispatches_to_run_fn(
    spies: dict[str, list], command: str, flag: str, value: str
) -> None:
    """A valid command + non-empty arg reaches the matching run_* once (Req 7.1)."""
    rc = main.main([command, flag, value])
    assert rc == 0
    assert spies[command] == [value]
    # No other run_* was invoked.
    for other in spies:
        if other != command:
            assert spies[other] == []


# --------------------------------------------------------------------------- #
# missing / empty / whitespace rejection, no job work (Req 7.2)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("command", ["produce", "research"])
def test_topic_command_requires_topic_missing(
    spies: dict[str, list], command: str
) -> None:
    """produce/research without --topic are rejected before any run_* (Req 7.2)."""
    with pytest.raises(SystemExit) as exc:
        main.main([command])
    assert exc.value.code == 2
    assert all(calls == [] for calls in spies.values())


@pytest.mark.parametrize("command", ["produce", "research"])
@pytest.mark.parametrize("bad", ["", "   ", "\t\n"])
def test_topic_command_rejects_empty_and_whitespace(
    spies: dict[str, list], command: str, bad: str
) -> None:
    """Empty / whitespace-only --topic is rejected before any run_* (Req 7.2)."""
    with pytest.raises(SystemExit) as exc:
        main.main([command, "--topic", bad])
    assert exc.value.code == 2
    assert all(calls == [] for calls in spies.values())


@pytest.mark.parametrize("command", ["render", "voice", "assemble"])
def test_job_id_command_requires_job_id_missing(
    spies: dict[str, list], command: str
) -> None:
    """render/voice without --job-id are rejected before any run_* (Req 7.2)."""
    with pytest.raises(SystemExit) as exc:
        main.main([command])
    assert exc.value.code == 2
    assert all(calls == [] for calls in spies.values())


@pytest.mark.parametrize("command", ["render", "voice", "assemble"])
@pytest.mark.parametrize("bad", ["", "   ", "\t\n"])
def test_job_id_command_rejects_empty_and_whitespace(
    spies: dict[str, list], command: str, bad: str
) -> None:
    """Empty / whitespace-only --job-id is rejected before any run_* (Req 7.2)."""
    with pytest.raises(SystemExit) as exc:
        main.main([command, "--job-id", bad])
    assert exc.value.code == 2
    assert all(calls == [] for calls in spies.values())


# --------------------------------------------------------------------------- #
# unknown command (Req 7.1)
# --------------------------------------------------------------------------- #


def test_unknown_command_is_rejected(spies: dict[str, list]) -> None:
    """An unrecognized command is rejected and reaches no run_* (Req 7.1)."""
    with pytest.raises(SystemExit) as exc:
        main.main(["frobnicate", "--topic", "x"])
    assert exc.value.code == 2
    assert all(calls == [] for calls in spies.values())


def test_no_command_is_rejected(spies: dict[str, list]) -> None:
    """Invoking with no subcommand is rejected (subparsers required) (Req 7.1)."""
    with pytest.raises(SystemExit) as exc:
        main.main([])
    assert exc.value.code == 2
    assert all(calls == [] for calls in spies.values())


# --------------------------------------------------------------------------- #
# dispatch is reached only after validation (orchestration-only, Req 7.3)
# --------------------------------------------------------------------------- #


def test_valid_args_reach_run_fn_after_validation(
    spies: dict[str, list], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A valid command reaches the matching run_* after validation passes (Req 7.3).

    Confirms dispatch wiring is live: a valid ``research`` invocation passes
    argument validation (no ``SystemExit``) and reaches ``run_research`` with the
    topic value. The ``spies`` fixture replaces every ``run_*`` with a recording
    stub, and config loading is stubbed so this exercises dispatch wiring only,
    not the real pipeline. (Since task 14.4 implemented ``run_research``, the
    point here is simply that validation passed and dispatch happened.)
    """
    # Stub config loading so dispatch does not depend on a real environment /
    # .env; a plain object with dry_run=False routes to the real (spied) run_*
    # rather than the dry-run flow. The spy ignores the config value anyway.
    class _Cfg:
        dry_run = False

    monkeypatch.setattr(main, "load_config", lambda: _Cfg())

    rc = main.main(["research", "--topic", "quantum error correction"])

    assert rc == 0
    assert spies["research"] == ["quantum error correction"]
    assert all(calls == [] for name, calls in spies.items() if name != "research")
