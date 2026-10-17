"""Thumbnail generation module for the VG pipeline.

Generates eye-catching video thumbnails for technical explainer jobs and topics
using OpenRouter's Unified Image API.
"""
from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Protocol

from openai import OpenAI

from vg.models import Config

logger = logging.getLogger("vg.thumbnail")


class ImageProvider(Protocol):
    """Vendor-neutral image generation interface."""

    def generate_image(
        self,
        prompt: str,
        model: str,
        timeout_s: int,
        aspect_ratio: str = "16:9",
    ) -> bytes:
        """Return raw image bytes for the given prompt and model."""
        ...


class OpenRouterImageProvider:
    """Concrete ``ImageProvider`` backed by the OpenAI SDK pointed at OpenRouter."""

    def __init__(self, config: Config, client: OpenAI | None = None) -> None:
        self._config = config
        self._client = client or OpenAI(
            api_key=config.openrouter_api_key.get_secret_value(),
            base_url=config.openrouter_base_url,
            timeout=float(config.api_timeout_s),
        )

    def generate_image(
        self,
        prompt: str,
        model: str,
        timeout_s: int,
        aspect_ratio: str = "16:9",
    ) -> bytes:
        """Submit image generation request to OpenRouter's /images endpoint."""
        logger.info(
            "Requesting thumbnail generation (model=%s, aspect_ratio=%s, timeout=%ss)",
            model,
            aspect_ratio,
            timeout_s,
        )
        logger.debug("Thumbnail prompt: %s", prompt)

        payload = {
            "model": model,
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
        }

        resp = self._client.post(
            path="/images",
            cast_to=dict,
            body=payload,
            options={"timeout": float(timeout_s)},
        )

        data = resp.get("data")
        if not data or not isinstance(data, list):
            raise RuntimeError(f"OpenRouter image generation failed: unexpected response {resp}")

        first = data[0]
        if "b64_json" in first and first["b64_json"]:
            return base64.b64decode(first["b64_json"])
        if "url" in first and first["url"]:
            import urllib.request  # noqa: PLC0415

            req = urllib.request.Request(
                first["url"],
                headers={"User-Agent": "vg/0.1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as img_resp:
                return img_resp.read()

        raise RuntimeError(f"OpenRouter image response contained no b64_json or url: {first}")


def build_thumbnail_prompt(
    title: str,
    visual_description: str | None = None,
    narration: str | None = None,
) -> str:
    """Synthesize an eye-catching YouTube thumbnail prompt from job metadata."""
    clean_title = title.strip()
    context_items: list[str] = []
    if visual_description and visual_description.strip():
        context_items.append(visual_description.strip())
    elif narration and narration.strip():
        context_items.append(narration.strip()[:200])

    context_str = f" Context and themes: {'; '.join(context_items)}." if context_items else ""

    return (
        f"Eye-catching, high-impact YouTube video thumbnail art for a technical explainer titled: '{clean_title}'.{context_str} "
        "Style: bold high-contrast digital illustration, vibrant gradient lighting, modern tech vector aesthetic, 3D isometric elements, cinematic glow, clean composition with central focal point, no small text, 16:9 aspect ratio."
    )


def generate_thumbnail(
    output_path: Path,
    prompt: str,
    model: str,
    provider: ImageProvider,
    timeout_s: int = 60,
    aspect_ratio: str = "16:9",
) -> Path:
    """Generate thumbnail image via the provider and persist it to output_path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img_bytes = provider.generate_image(
        prompt=prompt,
        model=model,
        timeout_s=timeout_s,
        aspect_ratio=aspect_ratio,
    )
    if not img_bytes:
        raise RuntimeError("Generated thumbnail image data is empty.")

    output_path.write_bytes(img_bytes)
    logger.info("Saved thumbnail (%d bytes) to %s", len(img_bytes), output_path)
    return output_path
