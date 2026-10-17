"""Unit tests for the thumbnail generation module and CLI command."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr

from vg.generate_thumbnail import (
    OpenRouterImageProvider,
    build_thumbnail_prompt,
    generate_thumbnail,
)
from vg.main import build_parser, main, run_thumbnail
from vg.models import Config, JobPaths, Scene, Script


def _sample_config(thumbnail_model: str = "test/image-model") -> Config:
    return Config(
        openrouter_api_key=SecretStr("sk-test-key"),
        llm_model="test/llm",
        tts_provider="openrouter",
        tts_model="test/tts",
        tts_voice="test/voice",
        thumbnail_model=thumbnail_model,
    )


class FakeImageProvider:
    def __init__(self, return_bytes: bytes = b"fake-png-data") -> None:
        self.return_bytes = return_bytes
        self.calls: list[dict] = []

    def generate_image(
        self,
        prompt: str,
        model: str,
        timeout_s: int,
        aspect_ratio: str = "16:9",
    ) -> bytes:
        self.calls.append(
            {
                "prompt": prompt,
                "model": model,
                "timeout_s": timeout_s,
                "aspect_ratio": aspect_ratio,
            }
        )
        return self.return_bytes


def test_build_thumbnail_prompt_with_visual_description() -> None:
    prompt = build_thumbnail_prompt(
        title="Database Pages and Records",
        visual_description="3D slotted page layout showing slots and records",
    )
    assert "Database Pages and Records" in prompt
    assert "3D slotted page layout" in prompt
    assert "16:9" in prompt


def test_build_thumbnail_prompt_minimal() -> None:
    prompt = build_thumbnail_prompt(title="B-Trees")
    assert "B-Trees" in prompt
    assert "16:9" in prompt


def test_generate_thumbnail_writes_to_disk(tmp_path: Path) -> None:
    provider = FakeImageProvider(return_bytes=b"sample-image-bytes")
    out_file = tmp_path / "sub" / "thumb.png"

    result_path = generate_thumbnail(
        output_path=out_file,
        prompt="A cool image",
        model="fake-model",
        provider=provider,
        timeout_s=30,
        aspect_ratio="16:9",
    )

    assert result_path == out_file
    assert out_file.read_bytes() == b"sample-image-bytes"
    assert len(provider.calls) == 1
    assert provider.calls[0]["model"] == "fake-model"
    assert provider.calls[0]["aspect_ratio"] == "16:9"


def test_openrouter_image_provider_b64() -> None:
    config = _sample_config()
    mock_client = MagicMock()
    provider = OpenRouterImageProvider(config, client=mock_client)

    raw_data = b"image-content-bytes"
    b64_str = base64.b64encode(raw_data).decode("ascii")

    mock_client.post.return_value = {"data": [{"b64_json": b64_str, "media_type": "image/png"}]}
    res = provider.generate_image(
        prompt="Test prompt",
        model="test/image-model",
        timeout_s=45,
        aspect_ratio="16:9",
    )
    assert res == raw_data
    mock_client.post.assert_called_once()
    call_kwargs = mock_client.post.call_args.kwargs
    assert call_kwargs["path"] == "/images"
    assert call_kwargs["body"]["model"] == "test/image-model"
    assert call_kwargs["body"]["aspect_ratio"] == "16:9"


def test_openrouter_image_provider_empty_error() -> None:
    config = _sample_config()
    mock_client = MagicMock()
    provider = OpenRouterImageProvider(config, client=mock_client)

    mock_client.post.return_value = {"data": []}
    with pytest.raises(RuntimeError, match="unexpected response"):
        provider.generate_image(
            prompt="Test prompt",
            model="test/image-model",
            timeout_s=45,
        )


def test_run_thumbnail_missing_config_fails(tmp_path: Path) -> None:
    # thumbnail_model is empty
    config = _sample_config(thumbnail_model="")
    parser = build_parser()
    args = parser.parse_args(["thumbnail", "--topic", "Database Indexes"])

    sink = pytest.MonkeyPatch()
    code = run_thumbnail(args, config)
    assert code == 2


def test_run_thumbnail_with_job_id(tmp_path: Path) -> None:
    job_id = "20261017T000000Z-database-pages"
    job_dir = tmp_path / job_id
    job_dir.mkdir(parents=True)

    script = Script(
        scenes=[
            Scene(
                scene_id="s1",
                title="Slotted Pages in DBMS",
                narration="Pages are fixed-size chunks on disk.",
                visual_description="Isometric view of disk pages",
                technical_claims=["Claim 1"],
                source_ids=["src1"],
            )
        ]
    )
    (job_dir / "script.json").write_text(script.model_dump_json(), encoding="utf-8")

    config = _sample_config()
    config.output_dir = tmp_path

    fake_provider = FakeImageProvider(return_bytes=b"job-thumbnail-bytes")
    parser = build_parser()
    args = parser.parse_args(["thumbnail", "--job-id", job_id])

    exit_code = run_thumbnail(args, config, provider=fake_provider)
    assert exit_code == 0
    expected_thumb = job_dir / "thumbnail.png"
    assert expected_thumb.is_file()
    assert expected_thumb.read_bytes() == b"job-thumbnail-bytes"
    assert "Slotted Pages in DBMS" in fake_provider.calls[0]["prompt"]


def test_run_thumbnail_with_topic_and_custom_output(tmp_path: Path) -> None:
    config = _sample_config()
    config.output_dir = tmp_path

    custom_out = tmp_path / "custom_thumb.png"
    fake_provider = FakeImageProvider(return_bytes=b"custom-thumb-bytes")
    parser = build_parser()
    args = parser.parse_args(
        [
            "thumbnail",
            "--topic",
            "Cache Coherence",
            "--output",
            str(custom_out),
            "--prompt",
            "A custom prompt for cache coherence",
        ]
    )

    exit_code = run_thumbnail(args, config, provider=fake_provider)
    assert exit_code == 0
    assert custom_out.is_file()
    assert custom_out.read_bytes() == b"custom-thumb-bytes"
    assert fake_provider.calls[0]["prompt"] == "A custom prompt for cache coherence"


def test_thumbnail_cli_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    # Missing both --job-id and --topic
    with pytest.raises(SystemExit) as exc_info:
        main(["thumbnail"])
    assert exc_info.value.code == 2

    # Empty --job-id and empty --topic
    with pytest.raises(SystemExit) as exc_info:
        main(["thumbnail", "--job-id", "   "])
    assert exc_info.value.code == 2
