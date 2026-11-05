"""Unit tests for the StickFigure animation component."""
from pathlib import Path

import numpy as np
import pytest
from manim import BLACK, BLUE, DOWN, LEFT, ORIGIN, RIGHT, UP, WHITE, Circle, Dot, Transform

from vg.components import Pose, SpeechBubble, StickFigure
from vg.render_video import introspect_manim_api, static_checks


def test_stick_figure_default_construction():
    """StickFigure constructs with default proportions and 13 submobjects."""
    fig = StickFigure()
    assert len(fig.submobjects) == 13
    assert fig._height == 2.8
    assert fig._has_face is True
    # Head and torso must be present
    assert isinstance(fig.head, Circle)
    assert isinstance(fig.left_eye, Dot)
    assert isinstance(fig.right_eye, Dot)


def test_stick_figure_custom_attributes():
    """StickFigure honors height, stroke_width, color, and has_face=False."""
    fig = StickFigure(
        height=3.5,
        color=BLUE,
        stroke_width=5.0,
        fill_color=WHITE,
        has_face=False,
    )
    assert fig._height == 3.5
    assert fig._stroke_width == 5.0
    assert fig._color == BLUE
    assert fig._has_face is False
    assert fig.left_eye.fill_opacity == 0.0


def test_stick_figure_anchors_shift_with_figure():
    """Anchor properties accurately reflect the position of the shifted figure."""
    fig = StickFigure(height=2.0)
    orig_neck = np.copy(fig.neck)
    orig_pelvis = np.copy(fig.pelvis)
    orig_r_hand = np.copy(fig.right_hand)

    shift_vec = 2.0 * RIGHT + 1.5 * UP
    fig.shift(shift_vec)

    np.testing.assert_allclose(fig.neck, orig_neck + shift_vec, atol=1e-5)
    np.testing.assert_allclose(fig.pelvis, orig_pelvis + shift_vec, atol=1e-5)
    np.testing.assert_allclose(fig.right_hand, orig_r_hand + shift_vec, atol=1e-5)


def test_stick_figure_pose_presets():
    """All predefined Pose presets resolve and apply without error."""
    presets = [
        Pose.NEUTRAL,
        Pose.POINTING_RIGHT,
        Pose.POINTING_LEFT,
        Pose.POINTING_UP,
        Pose.WAVING,
        Pose.WAVING_OUT,
        Pose.THINKING,
        Pose.SHRUGGING,
        Pose.CELEBRATING,
        Pose.HANDS_ON_HIPS,
        Pose.WALKING_1,
        Pose.WALKING_2,
    ]
    fig = StickFigure()
    for preset in presets:
        assert isinstance(preset, Pose)
        fig.apply_pose(preset)


def test_pose_from_name_resolution():
    """Pose.from_name correctly parses case-insensitive and hyphenated names."""
    assert Pose.from_name("thinking") == Pose.THINKING
    assert Pose.from_name("Pointing_Right") == Pose.POINTING_RIGHT
    assert Pose.from_name("pointing-left") == Pose.POINTING_LEFT
    assert Pose.from_name("celebrating") == Pose.CELEBRATING

    with pytest.raises(ValueError, match="Unknown pose"):
        Pose.from_name("non_existent_pose")


def test_stick_figure_point_to():
    """figure.point_to directs the arm toward target coordinate or Mobject."""
    fig = StickFigure().to_edge(LEFT)
    target_pt = np.array([3.0, 2.0, 0.0])

    anim = fig.point_to(target_pt, arm="right")
    assert isinstance(anim, Transform)

    # Pointing to a Manim Mobject
    dot = Dot(point=RIGHT * 3.0)
    anim_mob = fig.point_to(dot, arm="right")
    assert isinstance(anim_mob, Transform)


def test_stick_figure_gestures():
    """High-level gesture helpers (think, shrug, celebrate, wave) return valid animations."""
    fig = StickFigure()
    assert isinstance(fig.think(), Transform)
    assert isinstance(fig.shrug(), Transform)
    assert isinstance(fig.celebrate(), Transform)

    wave_anim = fig.wave(repetitions=2)
    assert wave_anim is not None


def test_speech_bubble_and_say():
    """SpeechBubble and figure.say create anchored dialogue bubbles."""
    fig = StickFigure().move_to(ORIGIN)
    bubble, anim = fig.say("Explaining the Kalman filter")
    assert isinstance(bubble, SpeechBubble)
    assert anim is not None
    assert len(bubble.submobjects) == 3  # box, tail, text_mobject


def test_static_checks_allows_stick_figure_imports(tmp_path: Path):
    """Generated animation scripts importing StickFigure pass static_checks."""
    scene_code = """from manim import *
from vg.components import StickFigure, Pose

class Explainer(Scene):
    def construct(self):
        fig = StickFigure().to_edge(LEFT)
        self.play(Create(fig))
        self.play(fig.pose_to(Pose.THINKING))
        bubble, anim = fig.say("Step 1")
        self.play(anim)
"""
    anim_path = tmp_path / "animation.py"
    anim_path.write_text(scene_code, encoding="utf-8")

    api_surface = introspect_manim_api()
    check_result = static_checks(anim_path, api_surface=api_surface)
    assert check_result.ok is True, f"static_checks failed: {check_result.detail}"
