"""A minimal, OFFLINE, known-good Manim scene used by the render integration test.

This file is a checked-in test *data* fixture (not a unit under test). It is a
tiny, self-contained Manim Community v0.22.0 scene that references only real,
stable top-level ``manim`` symbols (``Scene``, ``Circle``, ``Text``, ``Create``,
``VGroup``) and performs a short, low-cost animation. It requires NO network and
renders in a few seconds at low quality (``-ql`` => 480p15), so the real-render
integration test (Req 13.6) completes well within its 300 s budget.

The sole purpose of the render is to produce a NON-CORRUPT, decodable mp4; the
content is intentionally trivial.
"""
from manim import Circle, Create, Scene, Text, VGroup


class KnownGoodScene(Scene):
    """Draw a circle and a short label, then fade — a cheap, decodable render."""

    def construct(self) -> None:
        circle = Circle(radius=1.0)
        label = Text("vg", font_size=36)
        group = VGroup(circle, label)
        # A single short Create animation keeps the render tiny and fast while
        # still emitting real video frames so ffprobe can decode the output.
        self.play(Create(group), run_time=0.5)
        self.wait(0.1)
