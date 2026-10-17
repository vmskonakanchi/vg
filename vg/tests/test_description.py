"""Unit tests for the YouTube description generation module and CLI command."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import HttpUrl, SecretStr

from vg.generate_description import (
    OpenRouterDescriptionProvider,
    build_description_prompt,
    generate_description_file,
)
from vg.main import build_parser, main, run_description
from vg.models import Config, Scene, Script, Source


def _sample_config(content_model: str = "test/content-model") -> Config:
    return Config(
        openrouter_api_key=SecretStr("sk-test-key"),
        llm_model="test/llm",
        content_model=content_model,
        tts_provider="openrouter",
        tts_model="test/tts",
        tts_voice="test/voice",
    )


class FakeDescriptionProvider:
    def __init__(self, return_text: str = "# Sample Description\n\nContent here.") -> None:
        self.return_text = return_text
        self.calls: list[dict] = []

    def generate_description(
        self,
        prompt: str,
        model: str,
        timeout_s: int,
    ) -> str:
        self.calls.append({"prompt": prompt, "model": model, "timeout_s": timeout_s})
        return self.return_text


def test_build_description_prompt_with_script_and_sources() -> None:
    script = Script(
        scenes=[
            Scene(
                scene_id="s1",
                title="Slotted Pages Overview",
                narration="Pages store rows in fixed-size blocks.",
                visual_description="3D slotted page diagram",
                technical_claims=["Claim 1"],
                source_ids=["src1"],
            )
        ]
    )
    sources = [
        Source(
            id="src1",
            url=HttpUrl("https://example.com/db-pages"),
            title="Database Pages Explained",
            claims_supported=["Claim 1"],
        )
    ]
    prompt = build_description_prompt(
        script=script,
        sources=sources,
        research_md="Database storage engines use slotted pages.",
        topic="Database Storage Pages",
    )

    assert "Slotted Pages Overview" in prompt
    assert "https://example.com/db-pages" in prompt
    assert "Database Pages Explained" in prompt
    assert "Timestamps / Chapters" in prompt


def test_build_description_prompt_topic_only() -> None:
    prompt = build_description_prompt(topic="Raft Consensus")
    assert "Raft Consensus" in prompt
    assert "Video Title Suggestions" in prompt


def test_generate_description_file(tmp_path: Path) -> None:
    provider = FakeDescriptionProvider(return_text="# Generated YouTube Description\n\nWelcome back!")
    out_file = tmp_path / "artifacts" / "job-1" / "description.md"

    res_path = generate_description_file(
        output_path=out_file,
        prompt="Sample prompt",
        model="test-model",
        provider=provider,
        timeout_s=30,
    )

    assert res_path == out_file
    assert out_file.is_file()
    assert out_file.read_text(encoding="utf-8") == "# Generated YouTube Description\n\nWelcome back!"
    assert len(provider.calls) == 1
    assert provider.calls[0]["model"] == "test-model"


def test_openrouter_description_provider_calls_chat_completions() -> None:
    config = _sample_config()
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock(message=MagicMock(content="## Markdown Description"))]
    mock_client.chat.completions.create.return_value = mock_resp

    provider = OpenRouterDescriptionProvider(config, client=mock_client)
    result = provider.generate_description(
        prompt="Generate description for Paxos",
        model="deepseek/deepseek-v4.1-flash",
        timeout_s=50,
    )

    assert result == "## Markdown Description"
    mock_client.chat.completions.create.assert_called_once()
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "deepseek/deepseek-v4.1-flash"
    assert call_kwargs["timeout"] == 50.0


def test_run_description_with_job_id(tmp_path: Path) -> None:
    job_id = "20261017T000000Z-raft-algorithm"
    job_dir = tmp_path / job_id
    job_dir.mkdir(parents=True)

    script = Script(
        scenes=[
            Scene(
                scene_id="s1",
                title="Leader Election in Raft",
                narration="Raft elects leaders via randomized timers.",
                visual_description="Nodes communicating",
                technical_claims=["Claim 1"],
                source_ids=["src1"],
            )
        ]
    )
    (job_dir / "script.json").write_text(script.model_dump_json(), encoding="utf-8")
    (job_dir / "sources.json").write_text(
        json.dumps(
            [
                {
                    "id": "src1",
                    "url": "https://raft.github.io",
                    "title": "Raft Consensus",
                    "claims_supported": ["Claim 1"],
                }
            ]
        ),
        encoding="utf-8",
    )

    config = _sample_config()
    config.output_dir = tmp_path

    fake_provider = FakeDescriptionProvider(return_text="# Raft Description\n\nTimestamps:\n00:00 Intro")
    parser = build_parser()
    args = parser.parse_args(["description", "--job-id", job_id])

    exit_code = run_description(args, config, provider=fake_provider)
    assert exit_code == 0
    desc_file = job_dir / "description.md"
    assert desc_file.is_file()
    assert desc_file.read_text(encoding="utf-8") == "# Raft Description\n\nTimestamps:\n00:00 Intro"
    assert "Leader Election in Raft" in fake_provider.calls[0]["prompt"]
    assert "https://raft.github.io" in fake_provider.calls[0]["prompt"]


def test_run_description_with_topic_and_custom_output(tmp_path: Path) -> None:
    config = _sample_config()
    config.output_dir = tmp_path

    custom_out = tmp_path / "custom_desc.md"
    fake_provider = FakeDescriptionProvider(return_text="# Custom Topic Description")
    parser = build_parser()
    args = parser.parse_args(
        [
            "description",
            "--topic",
            "Garbage Collection in Go",
            "--output",
            str(custom_out),
        ]
    )

    exit_code = run_description(args, config, provider=fake_provider)
    assert exit_code == 0
    assert custom_out.is_file()
    assert custom_out.read_text(encoding="utf-8") == "# Custom Topic Description"
    assert "Garbage Collection in Go" in fake_provider.calls[0]["prompt"]


def test_description_cli_validation() -> None:
    # Missing both --job-id and --topic
    with pytest.raises(SystemExit) as exc_info:
        main(["description"])
    assert exc_info.value.code == 2

    # Empty --job-id
    with pytest.raises(SystemExit) as exc_info:
        main(["description", "--job-id", "  "])
    assert exc_info.value.code == 2
