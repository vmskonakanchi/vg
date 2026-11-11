"""Engineering Video Generator (VG) package.

A minimal CLI that turns a single topic string into a narrated technical
explainer MP4 via a staged pipeline:
Topic -> Research -> Manim codegen -> silent render -> human video gate ->
voiceover (TTS) -> human audio gate -> FFmpeg assembly -> final validation.

The four primary application files (main, research, render_video,
generate_voice) hold logic only; all concrete data models live in models.py.
"""
from . import scenes
from .components import Pose, SpeechBubble, StickFigure

__all__ = ["StickFigure", "Pose", "SpeechBubble", "scenes"]
