"""Unit tests for custom prompt guidelines in animation code generation and repair."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

import vg.main as main
from vg.models import Config, ResearchResult, Scene, Script, Source
from vg.render_video import (
    build_codegen_prompt,
    build_repair_prompt,
    generate_animation_code,
    resolve_guidelines,
)


def _minimal_research() -> ResearchResult:
    return ResearchResult(
        sources=[Source(id="s1", url="https://example.com", title="Title", claims_supported=["Claim 1"])],
        research_md="# Research\nTopic content",
        script=Script(
            scenes=[
                Scene(
                    scene_id="s1",
                    title="Scene 1",
                    narration="Hello world narration.",
                    visual_description="Show a circle",
                    technical_claims=["Claim 1"],
                    source_ids=["s1"],
                )
            ]
        ),
    )


def test_resolve_guidelines_none(tmp_path: Path):
    assert resolve_guidelines(None) is None
    assert resolve_guidelines(None, base_dir=tmp_path) is None
    assert resolve_guidelines("", base_dir=tmp_path) is None
    assert resolve_guidelines("   ", base_dir=tmp_path) is None


def test_resolve_guidelines_inline_text(tmp_path: Path):
    inline = "Use dark slate background and high contrast cyan accents."
    resolved = resolve_guidelines(inline, base_dir=tmp_path)
    assert resolved == inline


def test_resolve_guidelines_long_inline_text(tmp_path: Path):
    long_inline = (
        "Open in the first 5 seconds with the result: the same query takes X seconds on CSV "
        "and Y seconds on Parquet. No intro, no logo, no 'in this video'. Use only the "
        "benchmark numbers provided. Keep under 3 minutes. Show file sizes side by side, "
        "then explain why (columnar layout, compression, reading only needed columns) in simple steps. "
        "End with one sentence tying it back to how databases store data."
    )
    resolved = resolve_guidelines(long_inline, base_dir=tmp_path)
    assert resolved == long_inline


def test_resolve_guidelines_from_file_path(tmp_path: Path):
    f = tmp_path / "custom.txt"
    f.write_text("Custom style from file\nLine 2", encoding="utf-8")
    resolved = resolve_guidelines(str(f), base_dir=tmp_path)
    assert resolved == "Custom style from file\nLine 2"


def test_resolve_guidelines_auto_detect_guidelines_txt(tmp_path: Path):
    f = tmp_path / "guidelines.txt"
    f.write_text("Auto detected guidelines", encoding="utf-8")
    resolved = resolve_guidelines(None, base_dir=tmp_path)
    assert resolved == "Auto detected guidelines"


def test_resolve_guidelines_auto_detect_codegen_guidelines_txt(tmp_path: Path):
    f = tmp_path / "codegen_guidelines.txt"
    f.write_text("Fallback codegen guidelines", encoding="utf-8")
    resolved = resolve_guidelines(None, base_dir=tmp_path)
    assert resolved == "Fallback codegen guidelines"


def test_build_codegen_prompt_includes_guidelines():
    research = _minimal_research()
    api_surface = frozenset(["Scene", "Circle", "Text"])
    prompt = build_codegen_prompt(
        research,
        api_surface,
        guidelines="Use minimalist modern aesthetic",
        feedback="Shorten scene 1",
    )
    assert "=== CUSTOM ANIMATION GUIDELINES & STYLE CONSTRAINTS ===" in prompt
    assert "Use minimalist modern aesthetic" in prompt
    assert "=== REVISION FEEDBACK FROM REVIEW ===" in prompt
    assert "Shorten scene 1" in prompt


def test_build_codegen_prompt_omits_guidelines_when_none():
    research = _minimal_research()
    api_surface = frozenset(["Scene", "Circle", "Text"])
    prompt = build_codegen_prompt(research, api_surface, guidelines=None)
    assert "=== CUSTOM ANIMATION GUIDELINES & STYLE CONSTRAINTS ===" not in prompt


def test_build_repair_prompt_includes_guidelines():
    prompt = build_repair_prompt(
        current_source="class X(Scene): pass",
        failure_detail="NameError: name 'foo' is not defined",
        api_surface=frozenset(["Scene", "Text"]),
        guidelines="Stick to high contrast cyan elements",
    )
    assert "=== CUSTOM ANIMATION GUIDELINES & STYLE CONSTRAINTS ===" in prompt
    assert "Stick to high contrast cyan elements" in prompt
    assert "Maintain compliance with these user-specified guidelines while fixing the failure:" in prompt


def test_build_repair_prompt_omits_guidelines_when_none():
    prompt = build_repair_prompt(
        current_source="class X(Scene): pass",
        failure_detail="SyntaxError",
        api_surface=frozenset(["Scene", "Text"]),
        guidelines=None,
    )
    assert "=== CUSTOM ANIMATION GUIDELINES & STYLE CONSTRAINTS ===" not in prompt


def test_generate_animation_code_forwards_guidelines(tmp_path: Path):
    research = _minimal_research()
    config = MagicMock(spec=Config)
    config.effective_code_model = "code-model"

    captured_prompt = None

    def fake_generator(prompt: str) -> str:
        nonlocal captured_prompt
        captured_prompt = prompt
        return "class Sample(Scene):\n    def construct(self):\n        pass\n"

    out_file = generate_animation_code(
        research,
        tmp_path,
        provider=MagicMock(),
        config=config,
        generate=fake_generator,
        guidelines="Avoid large blocks of text",
    )
    assert out_file.is_file()
    assert captured_prompt is not None
    assert "=== CUSTOM ANIMATION GUIDELINES & STYLE CONSTRAINTS ===" in captured_prompt
    assert "Avoid large blocks of text" in captured_prompt


def test_cli_parser_guidelines_flag():
    parser = main.build_parser()
    args_produce = parser.parse_args(["produce", "--topic", "test", "--guidelines", "my guidelines"])
    assert args_produce.guidelines == "my guidelines"

    args_render = parser.parse_args(["render", "--job-id", "job-123", "--guidelines", "style.txt"])
    assert args_render.guidelines == "style.txt"


def test_run_produce_threads_guidelines(tmp_path: Path):
    captured_kwargs = {}

    def fake_generate(research, output_dir, provider, config, **kw):
        captured_kwargs.update(kw)
        p = Path(output_dir) / "animation.py"
        p.write_text("class Test(Scene):\n    def construct(self):\n        pass\n")
        return p

    def fake_render(anim, out, cfg, **kw):
        captured_kwargs["render_kw"] = kw
        return MagicMock(success=False, failed_phase="render", error_detail="stopped early")

    config = MagicMock(spec=Config)
    config.output_dir = tmp_path
    config.llm_model = "llm"
    config.effective_code_model = "code"

    def fake_early(cfg, **kw):
        return main.EarlyCheckResult(ok=True, failed_stage=None, detail=None, connectivity=None)

    def fake_research(topic, out_dir, provider, cfg):
        return _minimal_research()

    llm = MagicMock()
    llm.last_usage = None

    main.run_produce(
        "test topic",
        config,
        guidelines="Custom Style Prompt",
        early_checks_fn=fake_early,
        research_fn=fake_research,
        generate_animation_fn=fake_generate,
        render_fn=fake_render,
        llm_provider=llm,
        tts_provider=MagicMock(),
    )

    assert captured_kwargs.get("guidelines") == "Custom Style Prompt"
    assert captured_kwargs.get("render_kw", {}).get("guidelines") == "Custom Style Prompt"

    # Verify guidelines were persisted to the job directory
    jobs = list((tmp_path).glob("*-test-topic"))
    assert len(jobs) == 1
    job_guidelines = jobs[0] / "guidelines.txt"
    assert job_guidelines.is_file()
    assert job_guidelines.read_text(encoding="utf-8") == "Custom Style Prompt"


def test_run_render_threads_guidelines(tmp_path: Path):
    captured_kwargs = {}

    def fake_generate(research, output_dir, provider, config, **kw):
        captured_kwargs.update(kw)
        p = Path(output_dir) / "animation.py"
        p.write_text("class Test(Scene):\n    def construct(self):\n        pass\n")
        return p

    def fake_render(anim, out, cfg, **kw):
        captured_kwargs["render_kw"] = kw
        return MagicMock(success=True, failed_phase=None, error_detail=None)

    job_dir = tmp_path / "artifacts" / "job-1"
    job_dir.mkdir(parents=True)
    res = _minimal_research()
    (job_dir / "research.md").write_text(res.research_md, encoding="utf-8")
    (job_dir / "sources.json").write_text("[" + ",".join(s.model_dump_json() for s in res.sources) + "]", encoding="utf-8")
    (job_dir / "script.json").write_text(res.script.model_dump_json(), encoding="utf-8")

    config = MagicMock(spec=Config)
    config.output_dir = tmp_path / "artifacts"
    config.llm_model = "llm"
    config.render_width = 1920
    config.render_height = 1080
    config.render_fps = 30.0

    def fake_early(cfg, **kw):
        return main.EarlyCheckResult(ok=True, failed_stage=None, detail=None, connectivity=None)

    llm = MagicMock()
    llm.last_usage = None

    status = main.run_render(
        "job-1",
        config,
        guidelines="Render Guidelines",
        early_checks_fn=fake_early,
        generate_animation_fn=fake_generate,
        render_fn=fake_render,
        llm_provider=llm,
    )
    assert status == 0
    assert captured_kwargs.get("guidelines") == "Render Guidelines"
    assert captured_kwargs.get("render_kw", {}).get("guidelines") == "Render Guidelines"
    # Guidelines should also be saved into job_dir / guidelines.txt
    assert (job_dir / "guidelines.txt").read_text(encoding="utf-8") == "Render Guidelines"


def test_run_render_auto_discovers_job_guidelines(tmp_path: Path):
    captured_kwargs = {}

    def fake_generate(research, output_dir, provider, config, **kw):
        captured_kwargs.update(kw)
        p = Path(output_dir) / "animation.py"
        p.write_text("class Test(Scene):\n    def construct(self):\n        pass\n")
        return p

    def fake_render(anim, out, cfg, **kw):
        captured_kwargs["render_kw"] = kw
        return MagicMock(success=True, failed_phase=None, error_detail=None)

    job_dir = tmp_path / "artifacts" / "job-2"
    job_dir.mkdir(parents=True)
    res = _minimal_research()
    (job_dir / "research.md").write_text(res.research_md, encoding="utf-8")
    (job_dir / "sources.json").write_text("[" + ",".join(s.model_dump_json() for s in res.sources) + "]", encoding="utf-8")
    (job_dir / "script.json").write_text(res.script.model_dump_json(), encoding="utf-8")
    (job_dir / "guidelines.txt").write_text("Existing Job Guidelines", encoding="utf-8")

    config = MagicMock(spec=Config)
    config.output_dir = tmp_path / "artifacts"
    config.llm_model = "llm"
    config.render_width = 1920
    config.render_height = 1080
    config.render_fps = 30.0

    def fake_early(cfg, **kw):
        return main.EarlyCheckResult(ok=True, failed_stage=None, detail=None, connectivity=None)

    llm = MagicMock()
    llm.last_usage = None

    # Run render WITHOUT passing guidelines; it should auto-detect from job_dir/guidelines.txt
    status = main.run_render(
        "job-2",
        config,
        guidelines=None,
        early_checks_fn=fake_early,
        generate_animation_fn=fake_generate,
        render_fn=fake_render,
        llm_provider=llm,
    )
    assert status == 0
    assert captured_kwargs.get("guidelines") == "Existing Job Guidelines"
    assert captured_kwargs.get("render_kw", {}).get("guidelines") == "Existing Job Guidelines"


