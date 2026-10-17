"""Unit tests for interactive assembly sync prompt and CLI controls."""
import io
from pathlib import Path

import pytest

import vg.main as main
from vg.main import prompt_assembly_sync
from vg.models import Config, JobPaths


def test_prompt_assembly_sync_option_stretch() -> None:
    """Option 1 or 'stretch' selects auto-stretch speed factor."""
    stream = io.StringIO("1\n")
    out = io.StringIO()
    speed, mode = prompt_assembly_sync(
        video_duration=20.0,
        narration_duration=16.0,
        stream=stream,
        out=out,
        timeout_s=5.0,
    )
    assert mode == "stretch"
    assert speed == pytest.approx(0.8)


def test_prompt_assembly_sync_option_pad() -> None:
    """Option 2 or 'pad' selects pad mode."""
    stream = io.StringIO("pad\n")
    out = io.StringIO()
    speed, mode = prompt_assembly_sync(
        video_duration=20.0,
        narration_duration=16.0,
        stream=stream,
        out=out,
        timeout_s=5.0,
    )
    assert mode == "pad"
    assert speed is None


def test_prompt_assembly_sync_option_custom() -> None:
    """Option 3 prompts for custom speed multiplier."""
    stream = io.StringIO("3\n0.85\n")
    out = io.StringIO()
    speed, mode = prompt_assembly_sync(
        video_duration=20.0,
        narration_duration=16.0,
        stream=stream,
        out=out,
        timeout_s=5.0,
    )
    assert mode == "custom"
    assert speed == pytest.approx(0.85)


def test_prompt_assembly_sync_direct_float() -> None:
    """Entering a float directly (e.g. 0.9) selects custom speed."""
    stream = io.StringIO("0.9\n")
    out = io.StringIO()
    speed, mode = prompt_assembly_sync(
        video_duration=20.0,
        narration_duration=16.0,
        stream=stream,
        out=out,
        timeout_s=5.0,
    )
    assert mode == "custom"
    assert speed == pytest.approx(0.9)


def test_prompt_assembly_sync_option_exact() -> None:
    """Option 4 or 'exact' selects exact mode."""
    stream = io.StringIO("4\n")
    out = io.StringIO()
    speed, mode = prompt_assembly_sync(
        video_duration=20.0,
        narration_duration=16.0,
        stream=stream,
        out=out,
        timeout_s=5.0,
    )
    assert mode == "exact"
    assert speed is None


def test_cli_flags_parsed_and_applied(monkeypatch) -> None:
    """main parses --audio-speed and --sync-mode and passes to config."""
    recorded_config = {}

    def _fake_run_assemble(job_id: str, config: Config, **kwargs):
        recorded_config["audio_speed"] = config.audio_speed
        recorded_config["sync_mode"] = config.sync_mode
        recorded_config["interactive_assembly"] = config.interactive_assembly
        return 0

    monkeypatch.setattr("vg.main.run_assemble", _fake_run_assemble)
    monkeypatch.setattr(
        "vg.main.load_config",
        lambda: Config(
            _env_file=None,
            openrouter_api_key="sk-test",
            llm_model="model",
            tts_provider="openrouter",
            tts_model="model",
            tts_voice="voice",
        ),
    )

    exit_code = main.main([
        "assemble",
        "--job-id", "test-job",
        "--audio-speed", "0.75",
        "--sync-mode", "stretch",
        "--no-interactive",
    ])
    assert exit_code == 0
    assert recorded_config["audio_speed"] == 0.75
    assert recorded_config["sync_mode"] == "stretch"
    assert recorded_config["interactive_assembly"] is False
