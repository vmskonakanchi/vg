"""YouTube description and metadata generation module for the VG pipeline.

Generates structured, publish-ready YouTube video descriptions in Markdown
using OpenRouter's LLM endpoints.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

from openai import OpenAI

from vg.models import Config, Script, Source

logger = logging.getLogger("vg.description")


class DescriptionProvider(Protocol):
    """Vendor-neutral interface for generating descriptions."""

    def generate_description(
        self,
        prompt: str,
        model: str,
        timeout_s: int,
    ) -> str:
        """Return generated Markdown content for the given prompt and model."""
        ...


class OpenRouterDescriptionProvider:
    """Concrete ``DescriptionProvider`` backed by the OpenAI SDK pointed at OpenRouter."""

    def __init__(self, config: Config, client: OpenAI | None = None) -> None:
        self._config = config
        self._client = client or OpenAI(
            base_url=config.openrouter_base_url,
            api_key=config.openrouter_api_key.get_secret_value(),
            timeout=float(config.api_timeout_s),
        )

    def generate_description(
        self,
        prompt: str,
        model: str,
        timeout_s: int,
    ) -> str:
        """Submit chat completion request for YouTube description generation."""
        logger.info(
            "Requesting YouTube description generation (model=%s, timeout=%ss)",
            model,
            timeout_s,
        )
        resp = self._client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert YouTube content strategist and technical writer for engineering "
                        "and computer science educational videos. Create high-engagement, well-structured, "
                        "professional YouTube descriptions formatted in clean Markdown. Include title options, "
                        "a punchy overview hook, timestamps/chapters, key takeaways, resources/citations, and hashtags."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            timeout=float(timeout_s),
        )
        content = resp.choices[0].message.content or ""
        return content.strip()


def build_description_prompt(
    script: Script | None = None,
    sources: list[Source] | None = None,
    research_md: str | None = None,
    topic: str | None = None,
) -> str:
    """Construct a detailed prompt for generating a structured YouTube video description."""
    parts = [
        "Generate a complete, publish-ready YouTube video description in Markdown for the following technical explainer video.\n"
    ]

    if topic:
        parts.append(f"### Topic\n{topic}\n")

    if script and script.scenes:
        parts.append("### Storyboard & Scenes:")
        for idx, scene in enumerate(script.scenes, start=1):
            parts.append(
                f"Scene {idx}: {scene.title}\n"
                f"- Narration: {scene.narration}\n"
                f"- Visuals: {scene.visual_description}\n"
            )
        parts.append("")

    if sources:
        parts.append("### Cited Reference Sources:")
        for src in sources:
            parts.append(f"- [{src.title}]({src.url})")
        parts.append("")

    if research_md:
        excerpt = research_md.strip()[:1500]
        parts.append(f"### Technical Context:\n{excerpt}\n")

    parts.append(
        "### Required Output Structure (Markdown):\n"
        "1. **Video Title Suggestions** (3 clickable, high-CTR, SEO-friendly title ideas)\n"
        "2. **Overview Hook** (2-3 concise, engaging sentences explaining what this video is about and what the viewer will learn)\n"
        "3. **Timestamps / Chapters** (e.g. `00:00 - Introduction`, estimating ~15-30s per scene based on narration)\n"
        "4. **Key Takeaways** (3-5 concise bullet points)\n"
        "5. **Cited Sources & Further Reading** (include all cited links above formatted with markdown links)\n"
        "6. **Search Tags & Hashtags** (relevant tech hashtags and comma-separated tags for YouTube metadata)\n"
    )

    return "\n".join(parts)


def generate_description_file(
    output_path: Path,
    prompt: str,
    model: str,
    provider: DescriptionProvider,
    timeout_s: int = 60,
) -> Path:
    """Generate YouTube description markdown via provider and persist to output_path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = provider.generate_description(
        prompt=prompt,
        model=model,
        timeout_s=timeout_s,
    )
    if not content.strip():
        raise RuntimeError("Generated YouTube description content is empty.")

    output_path.write_text(content, encoding="utf-8")
    logger.info("Saved YouTube description (%d chars) to %s", len(content), output_path)
    return output_path
