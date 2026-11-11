"""Storyboard generation module for scene-based projects.

Researches a topic (web-grounded) and breaks it down into 3-6 discrete,
narrative scenes with focused narration and visual descriptions.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from vg.models import Config, Source
from vg.research import (
    ConnectivityError,
    InputValidationError,
    LLMProvider,
    _build_sources,
    _render_research_md,
    _validate_topic,
)

from .models import ProjectPaths, SceneData, SceneProject
from .project import get_scene_paths, save_project, save_scene

logger = logging.getLogger("vg.scenes.storyboard")

_STORYBOARD_SYSTEM_PROMPT = """You are an expert director and technical writer for animated engineering explainer videos.
Given technical research notes on a topic, break the topic down into an ordered series of 3 to 6 distinct, self-contained animation scenes.

CRITICAL RULES FOR EACH SCENE:
1. 'title': A short, clear headline for this scene beat.
2. 'narration': Spoken narration for the voiceover artist.
   - 35 to 70 words per scene (approx. 12 to 25 seconds spoken).
   - Conversational, precise, written for the EAR.
   - STRICTLY NO citations, author names, brackets like [1], or URLs.
3. 'visual_description': Concrete instructions on what animated diagrams, mobjects, charts, or transitions to display in Manim.
4. 'technical_claims': 1-3 specific facts or claims depicted in this scene.
5. 'guidelines': Any scene-specific visual style cues (colors, layout, stick figure gestures).

OUTPUT FORMAT:
Return ONLY a valid JSON array of scene objects. Do not wrap in markdown fences if possible, or use standard ```json ... ``` fences.
Example:
[
  {
    "title": "Introduction & Problem",
    "narration": "When tracking real-world objects like airplanes or self-driving cars, sensors are plagued by noise.",
    "visual_description": "A radar display with erratic, noisy measurements blinking around a true flight path.",
    "technical_claims": ["Raw sensor data contains gaussian measurement noise."],
    "guidelines": "Dark theme, green radar sweep, cyan trajectory line."
  }
]
"""


def _clean_json_text(raw: str) -> str:
    """Extract JSON array or object from potential markdown wrapping."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return text.strip()


def parse_storyboard_scenes(json_text: str) -> list[dict[str, Any]]:
    """Parse JSON text into a list of scene dictionaries."""
    cleaned = _clean_json_text(json_text)
    # Attempt to locate the outer JSON array if extra conversational text exists
    match = re.search(r"\[\s*\{.*\}\s*\]", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse LLM storyboard output as JSON: {exc}\nRaw: {raw_text[:300]}") from exc

    if not isinstance(parsed, list) or len(parsed) == 0:
        raise ValueError("Storyboard JSON output must be a non-empty list of scene objects.")

    return parsed


def generate_storyboard(
    project: SceneProject,
    project_paths: ProjectPaths,
    provider: LLMProvider,
    config: Config,
    target_scenes: int = 4,
) -> SceneProject:
    """Research topic and generate a multi-scene storyboard.

    Saves research.md, sources.json, project.json, and scaffolds all scenes/.
    """
    topic = project.topic
    _validate_topic(topic)

    # 1. Web research (or reuse existing research.md if present)
    if project_paths.research_md.is_file() and project_paths.sources_json.is_file():
        logger.info("Reusing existing research artifacts from %s", project_paths.root)
        research_content = project_paths.research_md.read_text(encoding="utf-8")
        sources_raw = json.loads(project_paths.sources_json.read_text(encoding="utf-8"))
        sources = [Source.model_validate(s) for s in sources_raw]
    else:
        logger.info("Conducting web-grounded research for topic: %s", topic)
        conn = provider.connectivity_check()
        if not conn.web_search_available or conn.citations_returned < 1:
            raise ConnectivityError(f"Web research unavailable: {conn.detail}")

        response = provider.research(topic, timeout_s=config.api_timeout_s)
        if not response.citations:
            raise ConnectivityError("Research call returned no citations.")

        sources = _build_sources(response.citations)
        research_content = response.content
        research_md = _render_research_md(topic, research_content, sources)

        # Write research artifacts
        project_paths.research_md.write_text(research_md, encoding="utf-8")
        sources_payload = json.dumps([s.model_dump(mode="json") for s in sources], indent=2)
        project_paths.sources_json.write_text(sources_payload + "\n", encoding="utf-8")

    # 2. Break down research into discrete scenes
    logger.info("Generating multi-scene storyboard (target %d scenes)", target_scenes)
    prompt = (
        f"Topic: {topic}\n"
        f"Target number of scenes: {target_scenes}\n"
        f"{f'Global visual guidelines: {project.global_guidelines}' if project.global_guidelines else ''}\n\n"
        f"Technical Research Notes:\n{research_content}\n\n"
        "Generate the structured JSON scene breakdown now:"
    )

    create_fn = getattr(provider, "_create", None)
    if not callable(create_fn):
        raise RuntimeError("LLMProvider does not support chat completion (_create).")

    messages = [
        {"role": "system", "content": _STORYBOARD_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    try:
        completion = create_fn(
            messages,
            config.api_timeout_s,
            model=config.effective_code_model,
        )
    except TypeError:
        completion = create_fn(messages, config.api_timeout_s)

    from vg.research import _get, _message_of

    msg = _message_of(completion)
    raw_output = _get(msg, "content", None) or ""
    scenes_data = parse_storyboard_scenes(raw_output)

    # 3. Build SceneData objects and scaffold directories
    project.scenes = []
    for i, s_dict in enumerate(scenes_data, start=1):
        scene_id = f"scene-{i}"
        scene = SceneData(
            scene_id=scene_id,
            order=i,
            title=str(s_dict.get("title", f"Scene {i}")).strip(),
            narration=str(s_dict.get("narration", "")).strip(),
            visual_description=str(s_dict.get("visual_description", "")).strip(),
            technical_claims=[str(c).strip() for c in s_dict.get("technical_claims", [])],
            guidelines=s_dict.get("guidelines"),
            duration_s=None,
            status="draft",
        )
        project.scenes.append(scene)

        scene_paths = get_scene_paths(project_paths.root, scene_id)
        save_scene(scene, scene_paths)

    project.status = "draft"
    save_project(project, project_paths)
    logger.info("Storyboard generated with %d scenes", len(project.scenes))
    return project
