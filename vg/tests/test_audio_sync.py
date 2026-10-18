"""Unit tests for audio-first per-scene synchronization and pacing."""

import json
from io import StringIO
from pathlib import Path
import struct

import pytest
from pydantic import SecretStr

from vg import main
from vg.generate_voice import generate_synced_voiceover, _measure_wav_bytes_duration
from vg.models import (
    AudioGateDecision,
    AudioGateResult,
    AssemblyResult,
    Config,
    FinalValidation,
    ResearchResult,
    Scene,
    Script,
    Source,
    VideoGateDecision,
    VideoGateResult,
)
from vg.render_video import (
    build_codegen_prompt,
    generate_animation_code,
    introspect_manim_api,
)


def _make_dummy_wav(duration_s: float = 1.0, sample_rate: int = 16000) -> bytes:
    """Generate minimal valid PCM WAV bytes."""
    num_samples = int(sample_rate * duration_s)
    data = b"\x00\x00" * num_samples
    byte_rate = sample_rate * 2
    block_align = 2
    chunk_size = 36 + len(data)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        chunk_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        1,  # mono
        sample_rate,
        byte_rate,
        block_align,
        16,  # bits per sample
        b"data",
        len(data),
    )
    return header + data


def _config(tmp_path: Path, **overrides: object) -> Config:
    base: dict[str, object] = dict(
        openrouter_api_key=SecretStr("sk-test"),
        llm_model="test-llm",
        tts_provider="openrouter",
        tts_model="test-tts",
        tts_voice="test-voice",
        output_dir=tmp_path / "artifacts",
    )
    base.update(overrides)
    return Config(_env_file=None, **base)


def _research_result(num_scenes: int = 2) -> ResearchResult:
    scenes = []
    for i in range(1, num_scenes + 1):
        scenes.append(
            Scene(
                scene_id=f"sc{i}",
                title=f"Scene {i}",
                narration=f"Narration for scene {i} explaining technical details.",
                visual_description=f"Visuals for scene {i}.",
                technical_claims=[f"Claim {i}"],
                source_ids=["s1"],
            )
        )
    source = Source(
        id="s1",
        url="https://docs.example.com",
        title="Example Docs",
        claims_supported=[f"Claim {i}" for i in range(1, num_scenes + 1)],
    )
    return ResearchResult(
        research_md="# Research Topic\nKey facts.",
        sources=[source],
        script=Script(scenes=scenes),
    )


class _FakeTTSProvider:
    def __init__(self, chunk_duration_s: float = 2.0):
        self.chunk_duration_s = chunk_duration_s
        self.calls: list[str] = []

    def synthesize(self, text: str, voice: str, model: str) -> bytes:
        self.calls.append(text)
        return _make_dummy_wav(self.chunk_duration_s)


def test_measure_wav_bytes_duration():
    wav_1s = _make_dummy_wav(1.0)
    dur = _measure_wav_bytes_duration(wav_1s)
    assert abs(dur - 1.0) < 0.05

    wav_2_5s = _make_dummy_wav(2.5)
    dur2 = _measure_wav_bytes_duration(wav_2_5s)
    assert abs(dur2 - 2.5) < 0.05


def test_generate_synced_voiceover_writes_artifacts(tmp_path: Path):
    output_dir = tmp_path / "job1"
    output_dir.mkdir(parents=True)
    config = _config(tmp_path)
    research = _research_result(num_scenes=2)
    provider = _FakeTTSProvider(chunk_duration_s=2.0)

    wav_path, scene_durations = generate_synced_voiceover(
        research.script, output_dir, provider, config
    )

    assert wav_path.is_file()
    assert len(scene_durations) == 2
    # Scene 1: 2.0 + 0.25 pause = 2.25s
    # Scene 2: 2.0 + 0.0 pause = 2.00s
    assert abs(scene_durations[0] - 2.25) < 0.1
    assert abs(scene_durations[1] - 2.00) < 0.1

    timings_path = output_dir / "scene_timings.json"
    assert timings_path.is_file()
    timings = json.loads(timings_path.read_text(encoding="utf-8"))
    assert len(timings) == 2
    assert timings[0]["scene_id"] == "sc1"
    assert timings[0]["title"] == "Scene 1"
    assert "duration_s" in timings[0]

    report_path = output_dir / "voice_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["success"] is True


def test_build_codegen_prompt_includes_scene_durations():
    research = _research_result(num_scenes=2)
    api = frozenset(["Circle", "Square", "FadeIn"])
    prompt = build_codegen_prompt(
        research, api, scene_durations=[3.25, 5.50]
    )

    assert "=== AUDIO-FIRST TIMING CONSTRAINTS (CRITICAL) ===" in prompt
    assert "EXACT Scene Duration: 3.25s" in prompt
    assert "EXACT Scene Duration: 5.50s" in prompt
    assert "Audio-first sync" in prompt


def test_build_codegen_prompt_without_scene_durations():
    research = _research_result(num_scenes=2)
    api = frozenset(["Circle", "Square", "FadeIn"])
    prompt = build_codegen_prompt(research, api, scene_durations=None)

    assert "=== AUDIO-FIRST TIMING CONSTRAINTS (CRITICAL) ===" not in prompt
    assert "EXACT Scene Duration:" not in prompt
    assert "Target on-screen duration:" in prompt


def test_generate_animation_code_forwards_scene_durations(tmp_path: Path):
    output_dir = tmp_path / "job1"
    output_dir.mkdir(parents=True)
    config = _config(tmp_path)
    research = _research_result(num_scenes=1)

    captured_prompts: list[str] = []

    def fake_generator(prompt: str) -> str:
        captured_prompts.append(prompt)
        return "from manim import *\nclass S(Scene):\n  def construct(self): pass"

    generate_animation_code(
        research,
        output_dir,
        provider=object(),
        config=config,
        generate=fake_generator,
        scene_durations=[4.2],
    )

    assert len(captured_prompts) == 1
    assert "EXACT Scene Duration: 4.20s" in captured_prompts[0]


class _RenderOk:
    success = True
    failed_phase = None
    error_detail = None
    output_path = Path("video_silent.mp4")


class _Recorder:
    def __init__(self, tmp_path: Path):
        self.events: list[str] = []
        self.tmp_path = tmp_path
        self.last_scene_durations: list[float] | None = None

    def research(self, topic, output_dir, provider, config):
        self.events.append("research")
        return _research_result()

    def generate_animation(
        self, research, output_dir, provider, config, *, feedback=None, scene_durations=None, **_kw
    ):
        self.events.append(f"generate_animation(feedback={feedback!r})")
        self.last_scene_durations = scene_durations
        return Path(output_dir) / "animation.py"

    def render(self, animation_path, output_dir, config, *, provider=None, **_kw):
        self.events.append("render")
        return _RenderOk()

    def voiceover(self, script, output_dir, provider, config):
        self.events.append("voiceover")
        wav = Path(output_dir) / "voiceover.wav"
        wav.write_bytes(_make_dummy_wav(3.0))
        return wav

    def synced_voiceover(self, script, output_dir, provider, config):
        self.events.append("voiceover")
        wav = Path(output_dir) / "voiceover.wav"
        wav.write_bytes(_make_dummy_wav(3.0))
        return wav, [2.25, 2.0]

    def assemble(self, job, sync_tolerance_s, **_kw):
        self.events.append("assemble")
        return AssemblyResult(success=True, output_path=job.final_mp4, detail=None)

    def validate_final(self, path, *_a, **_kw):
        self.events.append("validate_final")
        return FinalValidation(
            success=True, has_video_stream=True, has_audio_stream=True, detail=None
        )


def _ok_early_checks(config, *, stage="research", **_kw):
    return main.EarlyCheckResult(ok=True, failed_stage=None, detail=None, connectivity=None)


def test_run_produce_audio_first_happy_path(tmp_path: Path):
    config = _config(tmp_path)
    rec = _Recorder(tmp_path)
    out = StringIO()

    def _approve_video(video_path, **_kw):
        return VideoGateResult(decision=VideoGateDecision.APPROVED)

    def _approve_audio(audio_path, regenerate, **_kw):
        return AudioGateResult(
            decision=AudioGateDecision.APPROVED, audio_path=audio_path, cycles_used=0
        )

    rc = main.run_produce(
        "TCP congestion control",
        config,
        audio_first=True,
        llm_provider=object(),
        tts_provider=object(),
        research_fn=rec.research,
        generate_animation_fn=rec.generate_animation,
        render_fn=rec.render,
        synced_voiceover_fn=rec.synced_voiceover,
        video_gate=_approve_video,
        audio_gate=_approve_audio,
        assemble_fn=rec.assemble,
        validate_final_fn=rec.validate_final,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc == 0
    # In audio-first mode, voiceover runs BEFORE generate_animation and render:
    assert rec.events == [
        "research",
        "voiceover",
        "generate_animation(feedback=None)",
        "render",
        "render",
        "assemble",
        "validate_final",
    ]
    # And scene_durations was forwarded to generate_animation:
    assert rec.last_scene_durations == [2.25, 2.0]


def test_run_produce_audio_first_audio_gate_rejected(tmp_path: Path):
    config = _config(tmp_path)
    rec = _Recorder(tmp_path)
    out = StringIO()

    def _reject_audio(audio_path, regenerate, **_kw):
        return AudioGateResult(
            decision=AudioGateDecision.NOT_OBTAINED,
            audio_path=audio_path,
            message="User rejected narration",
            cycles_used=1,
        )

    rc = main.run_produce(
        "TCP congestion control",
        config,
        audio_first=True,
        llm_provider=object(),
        tts_provider=object(),
        research_fn=rec.research,
        generate_animation_fn=rec.generate_animation,
        render_fn=rec.render,
        synced_voiceover_fn=rec.synced_voiceover,
        audio_gate=_reject_audio,
        early_checks_fn=_ok_early_checks,
        out=out,
    )

    assert rc == 1
    # Stopped immediately after voiceover without running generate_animation or render:
    assert rec.events == ["research", "voiceover"]


def test_cli_parser_audio_first():
    parser = main.build_parser()
    args_default = parser.parse_args(["produce", "--topic", "quantum"])
    assert args_default.audio_first is True

    args_explicit = parser.parse_args(["produce", "--topic", "quantum", "--audio-first"])
    assert args_explicit.audio_first is True

    args_no = parser.parse_args(["produce", "--topic", "quantum", "--no-audio-first"])
    assert args_no.audio_first is False
