"""StickFigure animation component for Manim in VG.

Provides an articulated, customizable stick figure Mobject with pre-configured
poses (pointing, waving, thinking, shrugging, celebrating), inverse kinematics
pointing helpers, speech bubbles, and expression support.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from manim import (
    BLACK,
    DOWN,
    GRAY_B,
    LEFT,
    ORIGIN,
    PI,
    RIGHT,
    UP,
    WHITE,
    Animation,
    Arc,
    Circle,
    Create,
    Dot,
    Line,
    Mobject,
    Polygon,
    RoundedRectangle,
    Succession,
    Text,
    Transform,
    VGroup,
)

if TYPE_CHECKING:
    from manim.utils.color import ParsableManimColor


@dataclass
class Pose:
    """Joint angles (in degrees) and expression state for a StickFigure.

    Angles for arms and legs are specified as outward angles relative to
    the downward vertical of the torso. Positive angles rotate outward
    (away from the torso centerline).
    - upper_arm: angle of upper arm from downward vertical.
    - forearm: angle of forearm relative to upper arm (positive = further outward/upward).
    - thigh: angle of thigh from downward vertical.
    - shin: angle of shin relative to thigh.
    """

    left_arm: tuple[float, float] = (15.0, 5.0)
    right_arm: tuple[float, float] = (15.0, 5.0)
    left_leg: tuple[float, float] = (8.0, 0.0)
    right_leg: tuple[float, float] = (8.0, 0.0)
    head_tilt: float = 0.0
    expression: str = "neutral"

    # Predefined standard poses
    NEUTRAL: Pose | None = None
    POINTING_RIGHT: Pose | None = None
    POINTING_LEFT: Pose | None = None
    POINTING_UP: Pose | None = None
    WAVING: Pose | None = None
    WAVING_OUT: Pose | None = None
    THINKING: Pose | None = None
    SHRUGGING: Pose | None = None
    CELEBRATING: Pose | None = None
    HANDS_ON_HIPS: Pose | None = None
    WALKING_1: Pose | None = None
    WALKING_2: Pose | None = None

    @classmethod
    def from_name(cls, name: str) -> Pose:
        """Resolve a pose by case-insensitive name."""
        key = name.strip().upper().replace(" ", "_").replace("-", "_")
        pose = getattr(cls, key, None)
        if isinstance(pose, Pose):
            return pose
        # Try without POSE_ prefix if passed
        if key.startswith("POSE_"):
            pose = getattr(cls, key[5:], None)
            if isinstance(pose, Pose):
                return pose
        raise ValueError(
            f"Unknown pose: {name!r}. Available poses: NEUTRAL, POINTING_RIGHT, "
            "POINTING_LEFT, POINTING_UP, WAVING, THINKING, SHRUGGING, CELEBRATING, "
            "HANDS_ON_HIPS, WALKING_1, WALKING_2."
        )


# Initialize class presets
Pose.NEUTRAL = Pose(
    left_arm=(15.0, 5.0),
    right_arm=(15.0, 5.0),
    left_leg=(8.0, 0.0),
    right_leg=(8.0, 0.0),
    head_tilt=0.0,
    expression="neutral",
)

Pose.POINTING_RIGHT = Pose(
    left_arm=(15.0, 5.0),
    right_arm=(90.0, 0.0),
    left_leg=(8.0, 0.0),
    right_leg=(8.0, 0.0),
    head_tilt=0.0,
    expression="neutral",
)

Pose.POINTING_LEFT = Pose(
    left_arm=(90.0, 0.0),
    right_arm=(15.0, 5.0),
    left_leg=(8.0, 0.0),
    right_leg=(8.0, 0.0),
    head_tilt=0.0,
    expression="neutral",
)

Pose.POINTING_UP = Pose(
    left_arm=(15.0, 5.0),
    right_arm=(160.0, 0.0),
    left_leg=(8.0, 0.0),
    right_leg=(8.0, 0.0),
    head_tilt=-5.0,
    expression="happy",
)

Pose.WAVING = Pose(
    left_arm=(15.0, 5.0),
    right_arm=(115.0, 50.0),
    left_leg=(8.0, 0.0),
    right_leg=(8.0, 0.0),
    head_tilt=0.0,
    expression="happy",
)

Pose.WAVING_OUT = Pose(
    left_arm=(15.0, 5.0),
    right_arm=(115.0, -10.0),
    left_leg=(8.0, 0.0),
    right_leg=(8.0, 0.0),
    head_tilt=0.0,
    expression="happy",
)

Pose.THINKING = Pose(
    left_arm=(-35.0, 75.0),
    right_arm=(-40.0, 115.0),
    left_leg=(8.0, 0.0),
    right_leg=(8.0, 0.0),
    head_tilt=-8.0,
    expression="thinking",
)

Pose.SHRUGGING = Pose(
    left_arm=(50.0, 70.0),
    right_arm=(50.0, 70.0),
    left_leg=(8.0, 0.0),
    right_leg=(8.0, 0.0),
    head_tilt=8.0,
    expression="confused",
)

Pose.CELEBRATING = Pose(
    left_arm=(140.0, 0.0),
    right_arm=(140.0, 0.0),
    left_leg=(12.0, 0.0),
    right_leg=(12.0, 0.0),
    head_tilt=0.0,
    expression="happy",
)

Pose.HANDS_ON_HIPS = Pose(
    left_arm=(40.0, -85.0),
    right_arm=(40.0, -85.0),
    left_leg=(12.0, 0.0),
    right_leg=(12.0, 0.0),
    head_tilt=0.0,
    expression="neutral",
)

Pose.WALKING_1 = Pose(
    left_arm=(25.0, 0.0),
    right_arm=(-25.0, 0.0),
    left_leg=(-20.0, 10.0),
    right_leg=(20.0, 15.0),
    head_tilt=0.0,
    expression="neutral",
)

Pose.WALKING_2 = Pose(
    left_arm=(-25.0, 0.0),
    right_arm=(25.0, 0.0),
    left_leg=(20.0, 15.0),
    right_leg=(-20.0, 10.0),
    head_tilt=0.0,
    expression="neutral",
)


class SpeechBubble(VGroup):
    """Vector speech bubble anchored to a target point (e.g. stick figure head)."""

    def __init__(
        self,
        text: str,
        anchor_point: np.ndarray,
        direction: np.ndarray = UP + RIGHT,
        font_size: int = 22,
        bubble_color: ParsableManimColor = WHITE,
        text_color: ParsableManimColor = BLACK,
        stroke_color: ParsableManimColor = GRAY_B,
        stroke_width: float = 2.0,
        corner_radius: float = 0.25,
        padding: float = 0.35,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.text_mobject = Text(text, font_size=font_size, color=text_color)
        box_width = max(self.text_mobject.width + padding * 2, 1.2)
        box_height = max(self.text_mobject.height + padding * 1.5, 0.8)

        self.box = RoundedRectangle(
            corner_radius=corner_radius,
            width=box_width,
            height=box_height,
            fill_color=bubble_color,
            fill_opacity=1.0,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
        )
        norm_dir = direction / np.linalg.norm(direction)
        self.box.next_to(anchor_point, norm_dir, buff=0.4)
        self.text_mobject.move_to(self.box.get_center())

        # Triangular tail from anchor toward box corner
        box_edge = self.box.get_corner(-norm_dir)
        tail_vec = box_edge - anchor_point
        perp_vec = np.array([-tail_vec[1], tail_vec[0], 0.0])
        perp_norm = perp_vec / (np.linalg.norm(perp_vec) + 1e-8) * 0.12

        self.tail = Polygon(
            anchor_point + tail_vec * 0.15,
            box_edge - perp_norm,
            box_edge + perp_norm,
            fill_color=bubble_color,
            fill_opacity=1.0,
            stroke_width=0.0,
        )

        self.add(self.box, self.tail, self.text_mobject)


class StickFigure(VGroup):
    """Articulated Manim Stick Figure Mobject.

    Supports custom poses, pointing at scene objects, waving, thinking,
    shrugging, facial expressions, and anchored speech bubbles.
    """

    def __init__(
        self,
        height: float = 2.8,
        color: ParsableManimColor = WHITE,
        stroke_width: float = 3.5,
        fill_color: ParsableManimColor = BLACK,
        has_face: bool = True,
        initial_pose: Pose | str = "neutral",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._height = float(height)
        self._color = color
        self._stroke_width = float(stroke_width)
        self._fill_color = fill_color
        self._has_face = has_face

        # Proportions derived from height
        self._head_radius = self._height * 0.13
        self._torso_length = self._height * 0.35
        self._shoulder_offset = self._torso_length * 0.15
        self._shoulder_width = self._height * 0.11
        self._hip_width = self._height * 0.08
        self._upper_arm_length = self._height * 0.18
        self._forearm_length = self._height * 0.16
        self._thigh_length = self._height * 0.22
        self._shin_length = self._height * 0.20

        # Construct initial base skeleton at ORIGIN
        self._build_submobjects()

        # Apply initial pose
        resolved_pose = initial_pose if isinstance(initial_pose, Pose) else Pose.from_name(initial_pose)
        self.apply_pose(resolved_pose)

    def _build_submobjects(self) -> None:
        """Create initial geometric shapes and add to VGroup."""
        r = self._head_radius
        w = self._stroke_width
        col = self._color

        # Head (centered above torso)
        head_pos = UP * (self._torso_length / 2.0 + r)
        self.head = Circle(
            radius=r,
            stroke_width=w,
            color=col,
            fill_color=self._fill_color,
            fill_opacity=1.0,
        ).move_to(head_pos)

        # Facial features
        eye_r = max(r * 0.10, 0.02)
        self.left_eye = Dot(
            point=head_pos + LEFT * (r * 0.32) + UP * (r * 0.15),
            radius=eye_r,
            color=col,
        )
        self.right_eye = Dot(
            point=head_pos + RIGHT * (r * 0.32) + UP * (r * 0.15),
            radius=eye_r,
            color=col,
        )
        self.mouth = Arc(
            radius=r * 0.40,
            start_angle=-PI * 0.8,
            angle=PI * 0.6,
            stroke_width=w * 0.75,
            color=col,
        ).move_to(head_pos + DOWN * (r * 0.25))

        if not self._has_face:
            self.left_eye.set_opacity(0.0)
            self.right_eye.set_opacity(0.0)
            self.mouth.set_opacity(0.0)

        # Torso
        neck_pos = head_pos + DOWN * r
        pelvis_pos = neck_pos + DOWN * self._torso_length
        self.torso = Line(neck_pos, pelvis_pos, stroke_width=w, color=col)

        # Arms (initially straight down)
        shoulder_y = neck_pos[1] - self._shoulder_offset
        left_sh = np.array([-self._shoulder_width, shoulder_y, 0.0])
        right_sh = np.array([self._shoulder_width, shoulder_y, 0.0])

        self.left_upper_arm = Line(left_sh, left_sh + DOWN * self._upper_arm_length, stroke_width=w, color=col)
        self.left_forearm = Line(
            self.left_upper_arm.get_end(),
            self.left_upper_arm.get_end() + DOWN * self._forearm_length,
            stroke_width=w,
            color=col,
        )

        self.right_upper_arm = Line(right_sh, right_sh + DOWN * self._upper_arm_length, stroke_width=w, color=col)
        self.right_forearm = Line(
            self.right_upper_arm.get_end(),
            self.right_upper_arm.get_end() + DOWN * self._forearm_length,
            stroke_width=w,
            color=col,
        )

        # Legs (initially straight down)
        left_h = pelvis_pos + LEFT * self._hip_width
        right_h = pelvis_pos + RIGHT * self._hip_width

        self.left_thigh = Line(left_h, left_h + DOWN * self._thigh_length, stroke_width=w, color=col)
        self.left_shin = Line(
            self.left_thigh.get_end(),
            self.left_thigh.get_end() + DOWN * self._shin_length,
            stroke_width=w,
            color=col,
        )

        self.right_thigh = Line(right_h, right_h + DOWN * self._thigh_length, stroke_width=w, color=col)
        self.right_shin = Line(
            self.right_thigh.get_end(),
            self.right_thigh.get_end() + DOWN * self._shin_length,
            stroke_width=w,
            color=col,
        )

        # Add all components to this VGroup in consistent order
        self.add(
            self.torso,
            self.left_thigh,
            self.left_shin,
            self.right_thigh,
            self.right_shin,
            self.left_upper_arm,
            self.left_forearm,
            self.right_upper_arm,
            self.right_forearm,
            self.head,
            self.left_eye,
            self.right_eye,
            self.mouth,
        )

    # ----------------------------------------------------------------------- #
    # Dynamic Anchor Properties
    # ----------------------------------------------------------------------- #

    @property
    def head_center(self) -> np.ndarray:
        """Center coordinate of head."""
        return self.head.get_center()

    @property
    def head_top(self) -> np.ndarray:
        """Top edge coordinate of head (useful for bubbles/ideas)."""
        return self.head.get_top()

    @property
    def neck(self) -> np.ndarray:
        """Top of torso."""
        return self.torso.get_start()

    @property
    def pelvis(self) -> np.ndarray:
        """Bottom of torso."""
        return self.torso.get_end()

    @property
    def left_shoulder(self) -> np.ndarray:
        return self.left_upper_arm.get_start()

    @property
    def left_elbow(self) -> np.ndarray:
        return self.left_upper_arm.get_end()

    @property
    def left_hand(self) -> np.ndarray:
        return self.left_forearm.get_end()

    @property
    def right_shoulder(self) -> np.ndarray:
        return self.right_upper_arm.get_start()

    @property
    def right_elbow(self) -> np.ndarray:
        return self.right_upper_arm.get_end()

    @property
    def right_hand(self) -> np.ndarray:
        return self.right_forearm.get_end()

    @property
    def left_foot(self) -> np.ndarray:
        return self.left_shin.get_end()

    @property
    def right_foot(self) -> np.ndarray:
        return self.right_shin.get_end()

    # ----------------------------------------------------------------------- #
    # Posing & Forward Kinematics
    # ----------------------------------------------------------------------- #

    def _limb_direction(
        self,
        angle_deg: float,
        side: float,
        u_down: np.ndarray,
        u_right: np.ndarray,
    ) -> np.ndarray:
        """Calculate 3D unit vector for a limb segment given relative angle."""
        rad = math.radians(angle_deg)
        return math.cos(rad) * u_down + side * math.sin(rad) * u_right

    def apply_pose(self, pose: Pose | str) -> StickFigure:
        """Update joint positions in-place based on the given pose."""
        p = pose if isinstance(pose, Pose) else Pose.from_name(pose)

        # Coordinate axes derived from current torso orientation and length
        neck = self.torso.get_start()
        pelvis = self.torso.get_end()
        torso_vec = pelvis - neck
        torso_len = np.linalg.norm(torso_vec)
        if torso_len < 1e-6:
            u_down = DOWN
            scale = 1.0
        else:
            u_down = torso_vec / torso_len
            scale = torso_len / self._torso_length

        u_right = np.array([-u_down[1], u_down[0], 0.0])

        # Arms
        shoulder_base = neck + u_down * (self._shoulder_offset * scale)
        left_sh = shoulder_base - u_right * (self._shoulder_width * scale)
        right_sh = shoulder_base + u_right * (self._shoulder_width * scale)

        lua_len = self._upper_arm_length * scale
        lfa_len = self._forearm_length * scale

        # Left arm (side = -1)
        v_lua = self._limb_direction(p.left_arm[0], -1.0, u_down, u_right)
        left_el = left_sh + v_lua * lua_len
        v_lfa = self._limb_direction(p.left_arm[0] + p.left_arm[1], -1.0, u_down, u_right)
        left_hd = left_el + v_lfa * lfa_len

        self.left_upper_arm.put_start_and_end_on(left_sh, left_el)
        self.left_forearm.put_start_and_end_on(left_el, left_hd)

        # Right arm (side = +1)
        v_rua = self._limb_direction(p.right_arm[0], 1.0, u_down, u_right)
        right_el = right_sh + v_rua * lua_len
        v_rfa = self._limb_direction(p.right_arm[0] + p.right_arm[1], 1.0, u_down, u_right)
        right_hd = right_el + v_rfa * lfa_len

        self.right_upper_arm.put_start_and_end_on(right_sh, right_el)
        self.right_forearm.put_start_and_end_on(right_el, right_hd)

        # Legs
        left_hip = pelvis - u_right * (self._hip_width * scale)
        right_hip = pelvis + u_right * (self._hip_width * scale)

        lth_len = self._thigh_length * scale
        lsh_len = self._shin_length * scale

        # Left leg (side = -1)
        v_lth = self._limb_direction(p.left_leg[0], -1.0, u_down, u_right)
        left_kn = left_hip + v_lth * lth_len
        v_lsh = self._limb_direction(p.left_leg[0] + p.left_leg[1], -1.0, u_down, u_right)
        left_ft = left_kn + v_lsh * lsh_len

        self.left_thigh.put_start_and_end_on(left_hip, left_kn)
        self.left_shin.put_start_and_end_on(left_kn, left_ft)

        # Right leg (side = +1)
        v_rth = self._limb_direction(p.right_leg[0], 1.0, u_down, u_right)
        right_kn = right_hip + v_rth * lth_len
        v_rsh = self._limb_direction(p.right_leg[0] + p.right_leg[1], 1.0, u_down, u_right)
        right_ft = right_kn + v_rsh * lsh_len

        self.right_thigh.put_start_and_end_on(right_hip, right_kn)
        self.right_shin.put_start_and_end_on(right_kn, right_ft)

        # Head tilt
        if p.head_tilt != 0.0:
            tilt_rad = math.radians(p.head_tilt)
            head_dir = -u_down
            tilted_dir = math.cos(tilt_rad) * head_dir + math.sin(tilt_rad) * u_right
            head_c = neck + tilted_dir * (self._head_radius * scale)
            self.head.move_to(head_c)
            # Reposition eyes and mouth relative to new head center
            self._update_face(head_c, scale, p.expression)
        else:
            head_c = neck - u_down * (self._head_radius * scale)
            self.head.move_to(head_c)
            self._update_face(head_c, scale, p.expression)

        return self

    def _update_face(self, head_c: np.ndarray, scale: float, expression: str) -> None:
        """Update eyes and mouth positions based on head center and expression."""
        if not self._has_face:
            return

        r = self._head_radius * scale
        self.left_eye.move_to(head_c + LEFT * (r * 0.32) + UP * (r * 0.15))
        self.right_eye.move_to(head_c + RIGHT * (r * 0.32) + UP * (r * 0.15))

        # Mouth adjustments for expressions
        if expression == "happy":
            self.mouth.become(
                Arc(
                    radius=r * 0.45,
                    start_angle=-PI * 0.85,
                    angle=PI * 0.7,
                    stroke_width=self._stroke_width * 0.75,
                    color=self._color,
                ).move_to(head_c + DOWN * (r * 0.28))
            )
        elif expression in ("thinking", "confused"):
            self.mouth.become(
                Line(
                    head_c + DOWN * (r * 0.25) + LEFT * (r * 0.2),
                    head_c + DOWN * (r * 0.20) + RIGHT * (r * 0.2),
                    stroke_width=self._stroke_width * 0.75,
                    color=self._color,
                )
            )
        elif expression == "surprised":
            self.mouth.become(
                Circle(
                    radius=r * 0.15,
                    stroke_width=self._stroke_width * 0.75,
                    color=self._color,
                ).move_to(head_c + DOWN * (r * 0.28))
            )
        else:  # neutral
            self.mouth.become(
                Arc(
                    radius=r * 0.38,
                    start_angle=-PI * 0.8,
                    angle=PI * 0.6,
                    stroke_width=self._stroke_width * 0.75,
                    color=self._color,
                ).move_to(head_c + DOWN * (r * 0.25))
            )

    # ----------------------------------------------------------------------- #
    # High-level Animation Helpers
    # ----------------------------------------------------------------------- #

    def pose_to(self, pose: Pose | str, run_time: float = 1.0) -> Transform:
        """Return a Transform animation morphing the figure into ``pose``."""
        target = self.copy()
        target.apply_pose(pose)
        return Transform(self, target, run_time=run_time)

    def point_to(
        self,
        target: Mobject | np.ndarray | tuple[float, float, float] | list[float],
        arm: Literal["right", "left"] = "right",
        run_time: float = 1.0,
    ) -> Transform:
        """Directly point either arm at a target coordinate or Mobject."""
        if isinstance(target, Mobject):
            target_pt = target.get_center()
        else:
            target_pt = np.array(target, dtype=float)

        target_figure = self.copy()

        # Measure shoulder and arm parameters
        sh_pos = target_figure.right_shoulder if arm == "right" else target_figure.left_shoulder
        diff = target_pt - sh_pos
        diff_len = np.linalg.norm(diff)
        if diff_len < 1e-6:
            aim_dir = RIGHT if arm == "right" else LEFT
        else:
            aim_dir = diff / diff_len

        scale = np.linalg.norm(target_figure.torso.get_end() - target_figure.torso.get_start()) / self._torso_length
        lua = self._upper_arm_length * scale
        lfa = self._forearm_length * scale

        el_pos = sh_pos + aim_dir * lua
        hd_pos = sh_pos + aim_dir * (lua + lfa)

        if arm == "right":
            target_figure.right_upper_arm.put_start_and_end_on(sh_pos, el_pos)
            target_figure.right_forearm.put_start_and_end_on(el_pos, hd_pos)
        else:
            target_figure.left_upper_arm.put_start_and_end_on(sh_pos, el_pos)
            target_figure.left_forearm.put_start_and_end_on(el_pos, hd_pos)

        return Transform(self, target_figure, run_time=run_time)

    def wave(
        self,
        arm: Literal["right", "left"] = "right",
        repetitions: int = 2,
        run_time: float = 1.4,
    ) -> Animation:
        """Animate hand waving back and forth."""
        per_wave = run_time / (repetitions * 2 + 1)
        anim_list = [self.pose_to(Pose.WAVING, run_time=per_wave)]
        for _ in range(repetitions):
            anim_list.append(self.pose_to(Pose.WAVING_OUT, run_time=per_wave))
            anim_list.append(self.pose_to(Pose.WAVING, run_time=per_wave))
        return Succession(*anim_list)

    def think(self, run_time: float = 1.0) -> Transform:
        """Morph into thoughtful thinking pose."""
        return self.pose_to(Pose.THINKING, run_time=run_time)

    def shrug(self, run_time: float = 1.0) -> Transform:
        """Morph into shrugging/confused pose."""
        return self.pose_to(Pose.SHRUGGING, run_time=run_time)

    def celebrate(self, run_time: float = 1.0) -> Transform:
        """Morph into celebratory arms-up pose."""
        return self.pose_to(Pose.CELEBRATING, run_time=run_time)

    def say(
        self,
        text: str,
        direction: np.ndarray = UP + RIGHT,
        font_size: int = 22,
        **kwargs,
    ) -> tuple[SpeechBubble, Animation]:
        """Construct speech bubble anchored to head and return (bubble, Create(bubble))."""
        bubble = SpeechBubble(
            text,
            anchor_point=self.head_top,
            direction=direction,
            font_size=font_size,
            **kwargs,
        )
        return bubble, Create(bubble)
