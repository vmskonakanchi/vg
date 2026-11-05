"""Render_Module for the VG pipeline.

Primary application file. Generates Manim animation code against the installed
library, runs static checks, renders a silent video inside a restricted
subprocess sandbox with a repair loop, and validates the output with ffprobe.
No gates or assembly; no data-model definitions.

Implemented incrementally by later tasks.
"""
from __future__ import annotations

import importlib.metadata

# The single Manim release this pipeline is built and verified against. The
# gate is intentionally exact: Manim's public API shifts between minor
# releases, so generating code against any other version risks emitting
# symbols that do not exist in the installed library (Req 2.2, 2.3).
EXPECTED_MANIM_VERSION = "0.22.0"


class ManimVersionError(RuntimeError):
    """Raised when the installed Manim version is not the expected one.

    The message names both the detected and expected versions so the caller
    can report the mismatch without writing any ``animation.py`` (Req 2.3).
    """

    def __init__(self, detected: str, expected: str = EXPECTED_MANIM_VERSION) -> None:
        self.detected = detected
        self.expected = expected
        super().__init__(
            f"Unsupported Manim version: detected {detected!r}, "
            f"expected exactly {expected!r}."
        )


def _installed_manim_version() -> str:
    """Return the installed Manim distribution version as a string.

    Prefers distribution metadata (``importlib.metadata.version``) and falls
    back to ``manim.__version__`` if the distribution metadata is unavailable.
    """
    try:
        return importlib.metadata.version("manim")
    except importlib.metadata.PackageNotFoundError:
        import manim  # noqa: PLC0415 - fallback import only on metadata miss

        return str(getattr(manim, "__version__", ""))


def check_manim_version() -> str:
    """Verify the installed Manim version is exactly ``EXPECTED_MANIM_VERSION``.

    Returns the detected version string when it matches. Raises
    :class:`ManimVersionError` (naming detected vs expected) otherwise, so the
    caller aborts before writing ``animation.py`` (Req 2.3).
    """
    detected = _installed_manim_version()
    if detected != EXPECTED_MANIM_VERSION:
        raise ManimVersionError(detected, EXPECTED_MANIM_VERSION)
    return detected


def introspect_manim_api() -> frozenset[str]:
    """Return the public symbol names exported by the installed ``manim``.

    Prefers ``manim.__all__`` when present; otherwise falls back to the public
    names of ``dir(manim)`` (those not starting with an underscore). This API
    surface grounds the generation prompt and backs the static symbol check so
    generated code only references symbols that exist in the installed version
    (Req 2.2).
    """
    import manim  # noqa: PLC0415 - imported lazily so import errors surface here

    exported = getattr(manim, "__all__", None)
    if exported:
        names = {str(name) for name in exported}
    else:
        names = {name for name in dir(manim) if not name.startswith("_")}
    return frozenset(names)


# --------------------------------------------------------------------------- #
# Animation code generation (Req 2.1, 2.4, 2.5, 2.6)
# --------------------------------------------------------------------------- #
# `generate_animation_code` turns an *approved* ResearchResult into a Manim
# scene file. It is deliberately split into a pure prompt builder, a thin
# generation "seam", and the orchestration that gates on the Manim version,
# grounds the prompt in the installed API surface, and performs a
# validate-directory-then-write so no partial `animation.py` is ever left on a
# non-writable/missing directory. Static validation that generated symbols
# actually exist is task 7.3 and is intentionally NOT duplicated here.

import os  # noqa: E402  (grouped with the codegen helpers below)
from pathlib import Path  # noqa: E402
from typing import Any, Callable  # noqa: E402

from vg.models import Config, ResearchResult  # noqa: E402

# A code generator maps a fully-built prompt string to Manim source code. This
# is the single seam the LLM call goes through, so tests inject a FAKE that
# returns canned Manim source with no network and no real client (Req 13.4).
CodeGenerator = Callable[[str], str]


class AnimationCodegenError(RuntimeError):
    """Raised when animation code cannot be generated or written.

    Covers a non-existent/non-writable ``output_dir`` (Req 2.4) and an empty
    generation result. The message is caller-reportable; on any of these the
    orchestration writes no partial ``animation.py``.
    """


# The system/instruction preamble that fixes the "no new technical claims"
# constraint in the prompt itself. The model is told, in-band, that it may
# ONLY animate what the approved research states and MUST NOT introduce any
# technical claim absent from it (Req 2.1, 2.6).
_CODEGEN_INSTRUCTIONS = (
    "You generate a single self-contained Manim (Community v{version}) Python "
    "scene file for an engineering explainer video.\n"
    "HARD CONSTRAINTS:\n"
    "1. Derive ALL content EXCLUSIVELY from the APPROVED RESEARCH and the "
    "STORYBOARD provided below. Do NOT introduce any technical claim, fact, "
    "figure, or statement that is not already present in the approved research "
    "(Req 2.1, 2.6).\n"
    "2. Use ONLY API symbols that exist in the installed Manim {version}. The "
    "exact set of available top-level manim symbols is listed under INSTALLED "
    "MANIM API SURFACE; do not reference any manim symbol outside that set. "
    "Import manim with a single `from manim import *` at the top of the file "
    "(do NOT hand-write a partial import list - omitting a constant such as UP, "
    "DOWN, LEFT, RIGHT or ORIGIN causes a NameError at render) (Req 2.2).\n"
    "3. Output ONLY valid Python source for the scene file - no markdown "
    "fences, no commentary.\n"
    "4. Do NOT render citations, source names, author names, reference markers "
    "(e.g. '[1]'), bibliographies, or URLs anywhere on screen. The video shows "
    "concepts and diagrams only - never a sources/references list.\n"
    "5. PACE THE ANIMATION TO THE NARRATION. Each scene below lists a target "
    "on-screen duration in seconds derived from its narration. Choose run_time "
    "and self.wait(...) values so the scene's total animation time is close to "
    "that target (within about a second), so the finished video length matches "
    "the spoken voiceover. Favor self.wait() holds on a readable final frame "
    "rather than rushing; never pad with blank screens.\n"
)

# Spoken-word pacing used to turn a scene's narration into an on-screen time
# budget. ~150 words/minute is a natural narration rate (2.5 words/second);
# dividing the narration word count by this yields the seconds the animation
# should run so video length tracks the voiceover. A small floor keeps very
# short scenes from collapsing to zero.
_NARRATION_WORDS_PER_SECOND = 2.5
_MIN_SCENE_BUDGET_S = 3.0


def estimate_narration_seconds(narration: str) -> float:
    """Estimate spoken duration (seconds) of ``narration`` from its word count.

    Uses :data:`_NARRATION_WORDS_PER_SECOND` (~150 wpm) as a natural speaking
    rate and applies a small floor so a terse scene still gets a sensible
    on-screen budget. This is an ESTIMATE used only to pace the animation
    toward the voiceover length; the assembly stage still enforces the real
    narration/video sync tolerance against measured durations.
    """
    words = len(narration.split())
    return max(_MIN_SCENE_BUDGET_S, words / _NARRATION_WORDS_PER_SECOND)

# Extra HARD CONSTRAINT appended ONLY when no LaTeX toolchain is on PATH. The
# LaTeX-backed mobjects (Tex/MathTex and the numeric mobjects built on them)
# shell out to `latex` at render time, so on a machine without TeX they raise
# FileNotFoundError and the render fails. Forbidding them steers the model to
# the Pango-based text mobjects, which need no LaTeX. When LaTeX IS installed,
# this rule is omitted so math typesetting remains available.
_NO_LATEX_CONSTRAINT = (
    "4. No LaTeX is available in this environment, so DO NOT use any mobject "
    "that renders via LaTeX: NEVER use Tex, MathTex, Integer, DecimalNumber, "
    "Variable, or MathTable (and do not pass tex=... to tables). Render ALL "
    "text and numbers with Text or MarkupText instead (format numbers yourself "
    "with Python f-strings and animate them by replacing the Text mobject). "
    "Using any LaTeX-backed mobject will make the render fail.\n"
)

# Manim mobjects that invoke the `latex` binary at render time. `Tex`/`MathTex`
# are the roots; the numeric mobjects (`Integer`, `DecimalNumber`, `Variable`)
# and `MathTable` build on `MathTex`, and `Title`/`BulletedList` default to the
# Tex renderer. On a machine without a TeX toolchain any of these raises
# FileNotFoundError('latex'), so the static-check guard rejects them before a
# render is attempted. Kept in sync with the names called out in
# `_NO_LATEX_CONSTRAINT`.
_LATEX_BACKED_SYMBOLS: frozenset[str] = frozenset(
    {
        "Tex",
        "MathTex",
        "SingleStringMathTex",
        "Integer",
        "DecimalNumber",
        "Variable",
        "MathTable",
        "Title",
        "BulletedList",
    }
)


# StickFigure custom component documentation injected into codegen prompt
_STICK_FIGURE_DOCS = (
    "\n=== CUSTOM EXTENSION: STICK FIGURE ANIMATION ===\n"
    "You have access to a custom StickFigure Mobject from vg.components:\n"
    "    from vg.components import StickFigure, Pose\n"
    "\n"
    "Usage & capabilities:\n"
    "1. Create: figure = StickFigure(height=2.8, color=WHITE).to_edge(LEFT)\n"
    "2. Add to scene: self.play(Create(figure))\n"
    "3. Point at objects: self.play(figure.point_to(chart, arm='right'))\n"
    "4. Poses: self.play(figure.pose_to(Pose.THINKING)) or self.play(figure.think())\n"
    "   Available poses: Pose.NEUTRAL, Pose.POINTING_RIGHT, Pose.POINTING_LEFT, Pose.POINTING_UP,\n"
    "   Pose.WAVING, Pose.THINKING, Pose.SHRUGGING, Pose.CELEBRATING, Pose.HANDS_ON_HIPS\n"
    "5. Gestures: self.play(figure.wave()), self.play(figure.shrug()), self.play(figure.celebrate())\n"
    "6. Dialogue / speech bubble:\n"
    "   bubble, anim = figure.say('Look at this!')\n"
    "   self.play(anim)\n"
    "   self.wait(2)\n"
    "   self.play(FadeOut(bubble))\n"
)


def latex_available() -> bool:
    """Return whether a LaTeX compiler is resolvable on PATH.

    Manim's ``Tex``/``MathTex`` (and the numeric mobjects ``Integer`` /
    ``DecimalNumber`` / ``Variable`` built on them) invoke ``latex`` at render
    time. When no TeX distribution is installed those renders raise
    ``FileNotFoundError``, so the codegen/repair prompts forbid LaTeX-backed
    mobjects unless a compiler is present. Checks the common compilers
    (``latex``, ``xelatex``, ``lualatex``) so any TeX install counts.
    """
    return any(shutil.which(name) for name in ("latex", "xelatex", "lualatex"))


def resolve_guidelines(
    guidelines_arg: str | None = None,
    base_dir: Path | None = None,
) -> str | None:
    """Resolve custom animation code generation guidelines.

    Guidelines are strictly scoped per-job (under ``base_dir``, typically the
    job directory ``artifacts/<job_id>/``) or passed explicitly via ``guidelines_arg``.
    There is no global default repository root fallback.

    Order of precedence:
    1. Explicit ``guidelines_arg``: if it points to an existing file path, read and return
       its contents; otherwise treat it as inline prompt text.
    2. Per-job auto-discovery: if ``base_dir`` is provided and ``guidelines.txt`` or
       ``codegen_guidelines.txt`` exists directly under ``base_dir``, read and return its contents.
    3. Return None if neither is present.
    """
    if guidelines_arg is not None and guidelines_arg.strip():
        stripped = guidelines_arg.strip()
        try:
            candidate = Path(stripped)
            if not candidate.is_absolute() and base_dir is not None:
                candidate_in_base = base_dir / candidate
                if candidate_in_base.is_file():
                    return candidate_in_base.read_text(encoding="utf-8").strip() or None
            if candidate.is_file():
                return candidate.read_text(encoding="utf-8").strip() or None
        except (OSError, ValueError):
            pass
        return stripped

    if base_dir is not None:
        for filename in ("guidelines.txt", "codegen_guidelines.txt"):
            candidate = base_dir / filename
            if candidate.is_file():
                content = candidate.read_text(encoding="utf-8").strip()
                if content:
                    return content

    return None


def build_codegen_prompt(
    research: ResearchResult,
    api_surface: frozenset[str],
    *,
    guidelines: str | None = None,
    feedback: str | None = None,
    scene_durations: list[float] | None = None,
) -> str:
    """Build the grounded code-generation prompt from the approved research (Req 2.1, 2.2, 2.6).

    The prompt is grounded strictly in ``research.research_md`` plus, per Scene,
    its ``technical_claims`` and ``visual_description`` (and ``narration`` for
    pacing). The installed Manim API surface is embedded verbatim so the model
    can only reference symbols that exist in the installed version. Nothing
    outside the approved ResearchResult is introduced, which is how the
    "no new technical claims" rule is enforced at the prompt level - the model
    is given the research as its ONLY source material (Req 2.6).
    """
    # Deterministic ordering of the API surface keeps the prompt stable across
    # runs (frozenset iteration order is otherwise unspecified).
    api_list = ", ".join(sorted(api_surface))

    lines: list[str] = []
    instructions = _CODEGEN_INSTRUCTIONS.format(version=EXPECTED_MANIM_VERSION)
    if not latex_available():
        # No TeX toolchain -> forbid LaTeX-backed mobjects so the render does not
        # fail with FileNotFoundError('latex').
        instructions += _NO_LATEX_CONSTRAINT
    lines.append(instructions)

    if guidelines and guidelines.strip():
        lines.append("\n=== CUSTOM ANIMATION GUIDELINES & STYLE CONSTRAINTS ===")
        lines.append(guidelines.strip())

    if feedback and feedback.strip():
        lines.append("\n=== REVISION FEEDBACK FROM REVIEW ===")
        lines.append(feedback.strip())
        lines.append("Modify the animation code to address this feedback while keeping correct scenes and pacing.")

    if scene_durations:
        lines.append("\n=== AUDIO-FIRST TIMING CONSTRAINTS (CRITICAL) ===")
        lines.append(
            "Voiceover narration has already been pre-rendered into exact audio per scene. "
            "Each scene listed below has an EXACT duration in seconds. "
            "You MUST time your scene's animations and holds so that each scene's duration "
            "(sum of run_time and self.wait(...) calls) matches the specified EXACT duration. "
            "Do NOT let animations finish early or exceed the scene duration."
        )

    lines.append("\n=== INSTALLED MANIM API SURFACE (only these symbols exist) ===")
    lines.append(api_list)
    lines.append(_STICK_FIGURE_DOCS)
    lines.append("\n=== APPROVED RESEARCH (the ONLY source of technical content) ===")
    lines.append(research.research_md)
    lines.append("\n=== STORYBOARD (ordered scenes) ===")
    for index, scene in enumerate(research.script.scenes, start=1):
        # Each scene contributes only its approved, source-backed material. No
        # external knowledge is invited; the model animates what is here.
        lines.append(f"\n-- Scene {index}: {scene.title} (id={scene.scene_id}) --")
        if scene_durations and (index - 1) < len(scene_durations):
            dur = scene_durations[index - 1]
            lines.append(
                f"EXACT Scene Duration: {dur:.2f}s "
                f"(Audio-first sync: Spoken voiceover is {dur:.2f}s; sum of run_time and self.wait(...) must equal {dur:.2f}s)."
            )
        else:
            budget = estimate_narration_seconds(scene.narration)
            lines.append(
                f"Target on-screen duration: ~{budget:.0f}s "
                "(pace run_time/self.wait so the scene runs about this long)."
            )
        lines.append(f"Narration (for pacing only, do not restate as new facts): {scene.narration}")
        lines.append(f"Visual description: {scene.visual_description}")
        if scene.technical_claims:
            lines.append("Technical claims to depict (do not add any beyond these):")
            for claim in scene.technical_claims:
                lines.append(f"  - {claim}")
    lines.append(
        "\nGenerate the Manim scene file now, animating ONLY the storyboard "
        "above using ONLY the listed API symbols."
    )
    return "\n".join(lines)


def _call_create(create: Any, prompt: str, config: Config) -> Any:
    """Invoke a provider's ``_create`` chat seam for a non-research task.

    Targets ``config.effective_code_model`` (the dedicated code model, falling
    back to ``llm_model`` when ``CODE_LLM_MODEL`` is unset) via the ``model``
    keyword. Some provider ``_create`` implementations (notably simple test
    fakes) do not accept a ``model`` override; in that case we retry without it
    so the call still works against the provider's own default model.
    """
    messages = [{"role": "user", "content": prompt}]
    try:
        return create(messages, config.api_timeout_s, model=config.effective_code_model)
    except TypeError:
        # The seam does not accept a model override; call it the original way.
        return create(messages, config.api_timeout_s)


def _default_code_generator(provider: object, config: Config) -> CodeGenerator:
    """Return a :data:`CodeGenerator` backed by the LLM ``provider`` (Req 2.1).

    The research ``LLMProvider`` Protocol intentionally exposes only
    ``connectivity_check``/``research`` - it is not a code-generation seam, and
    this does NOT change that Protocol. For codegen we need a plain chat
    completion, so this helper duck-types the concrete provider: it uses the
    provider's low-level ``_create`` chat call when present (as on
    ``OpenRouterLLMProvider``) to issue a single generation request.

    Tests never reach this path - they inject their own ``generate`` callable -
    so no real client is constructed in the unit suite (Req 13.4).
    """
    create = getattr(provider, "_create", None)
    if not callable(create):
        # The injected provider cannot generate code and no explicit generator
        # was supplied: fail clearly rather than silently producing nothing.
        raise AnimationCodegenError(
            "No code generator available: the provider exposes no chat seam and "
            "no explicit `generate` callable was supplied."
        )

    def _generate(prompt: str) -> str:
        # Codegen targets the dedicated code model (falls back to llm_model when
        # CODE_LLM_MODEL is unset) rather than the web-search model, which is not
        # tuned to emit code. _create accepts the override when the provider is
        # the OpenRouter one; a fake provider's _create may not, so pass it
        # defensively.
        completion = _call_create(create, prompt, config)
        # Reuse the research module's defensive message/content extraction so we
        # tolerate both SDK objects and plain-dict shapes.
        from vg.research import _get, _message_of  # noqa: PLC0415 - avoid import cycle at module load

        message = _message_of(completion)
        content = _get(message, "content", None) or ""
        return str(content)

    return _generate


def _ensure_writable_dir(output_dir: Path) -> None:
    """Verify ``output_dir`` exists and is writable BEFORE any write (Req 2.4).

    Raises :class:`AnimationCodegenError` (naming the directory and reason) when
    the directory does not exist, is not a directory, or is not writable, so the
    caller aborts without writing a partial ``animation.py``. The check uses
    ``os.access`` plus a probe of the path's type; it creates nothing.
    """
    if not output_dir.exists():
        raise AnimationCodegenError(
            f"Output directory does not exist: {output_dir}"
        )
    if not output_dir.is_dir():
        raise AnimationCodegenError(
            f"Output path is not a directory: {output_dir}"
        )
    if not os.access(output_dir, os.W_OK | os.X_OK):
        raise AnimationCodegenError(
            f"Output directory is not writable: {output_dir}"
        )


def generate_animation_code(
    research: ResearchResult,
    output_dir: Path,
    provider: object,
    config: Config,
    *,
    generate: CodeGenerator | None = None,
    guidelines: str | None = None,
    feedback: str | None = None,
    scene_durations: list[float] | None = None,
) -> Path:
    """Generate ``animation.py`` from the approved research and return its absolute path.

    Flow (design.md, Req 2.1-2.6):

    1. Gate on the installed Manim version via :func:`check_manim_version`; if it
       is not exactly ``0.22.0`` this raises :class:`ManimVersionError` and no
       ``animation.py`` is written (Req 2.3, already owned by that helper).
    2. Introspect the installed ``manim`` API surface via
       :func:`introspect_manim_api` and ground the prompt in it so generated
       imports/symbols exist in the installed version (Req 2.2).
    3. Build a prompt derived EXCLUSIVELY from ``research`` (its ``research_md``
       plus each Scene's ``technical_claims``/``visual_description``) and
       generate code through the ``generate`` seam; the prompt forbids any
       technical claim absent from the approved research (Req 2.1, 2.6). Custom
       style/layout guidelines may be supplied via ``guidelines`` or auto-detected.
    4. Verify ``output_dir`` exists and is writable BEFORE writing; if not, abort
       with an error and write no partial ``animation.py`` (Req 2.4).
    5. Write ``animation.py`` into ``output_dir`` and return its ABSOLUTE path
       (Req 2.5).

    The ``generate`` seam is how the LLM call is injected: tests pass a FAKE
    returning canned Manim source (no network), and the default wires a chat
    call through the provider. Static validation that referenced symbols exist
    is task 7.3 and is intentionally not performed here.
    """
    # 1. Version gate first: abort before any generation/write on a mismatch so
    #    no partial animation.py is produced against the wrong library (Req 2.3).
    check_manim_version()

    # 2. Ground the prompt in the installed API surface (Req 2.2).
    api_surface = introspect_manim_api()

    # 3. Generate code derived from the approved research (Req 2.1, 2.6).
    generator = generate if generate is not None else _default_code_generator(provider, config)
    resolved_guidelines = guidelines
    if resolved_guidelines is None:
        resolved_guidelines = resolve_guidelines(None)

    prompt = build_codegen_prompt(
        research,
        api_surface,
        guidelines=resolved_guidelines,
        feedback=feedback,
        scene_durations=scene_durations,
    )
    source = generator(prompt)
    if not source or not source.strip():
        # An empty generation result cannot be a valid scene file; abort rather
        # than writing an empty animation.py.
        raise AnimationCodegenError("Code generation returned empty source.")

    # 4. Verify the output directory is writable BEFORE writing anything, so a
    #    missing/non-writable directory leaves no partial file behind (Req 2.4).
    _ensure_writable_dir(output_dir)

    # 5. Write animation.py and return its absolute path (Req 2.5).
    animation_path = (output_dir / "animation.py").resolve()
    animation_path.write_text(source, encoding="utf-8")
    return animation_path


# --------------------------------------------------------------------------- #
# Static checks (Req 3.1) — syntax + light Manim symbol check
# --------------------------------------------------------------------------- #
# `test_and_render` runs these BEFORE executing any generated code (Req 3.1).
# The pass is three cheap, deterministic stages — `ast.parse`, `py_compile`,
# then a light symbol check against the introspected API surface — all of which
# complete well under the 30 s upper bound the requirement sets. Sandbox
# execution and media validation are later tasks and are NOT performed here.

import ast  # noqa: E402  (grouped with the static-check helpers below)
import builtins  # noqa: E402
import py_compile  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402

# The whole static-check pass must finish within 30 s (Req 3.1). `ast.parse`
# and `py_compile` are effectively instantaneous for a single scene file and
# the symbol check is a set-membership walk, so this budget is an upper bound
# we assert against rather than a figure the fast stdlib operations approach.
STATIC_CHECK_BUDGET_S = 30.0


@dataclass(frozen=True)
class StaticCheckResult:
    """Outcome of the static-check pass over a generated ``animation.py``.

    ``ok`` is ``True`` only when parsing, compilation, and the light Manim
    symbol check all pass. ``phase`` names which stage decided the outcome
    (``"parse"``, ``"compile"``, ``"symbols"``, or ``"ok"``) and ``detail`` is
    a caller-reportable description — the syntax/compile error, or the missing
    manim symbol(s) — suitable for feeding into the repair loop (Req 3.5).
    ``elapsed_s`` records how long the pass took so the 30 s budget (Req 3.1)
    can be observed by callers and tests.
    """

    ok: bool
    phase: str
    detail: str
    elapsed_s: float = 0.0
    missing_symbols: tuple[str, ...] = ()


def _collect_referenced_manim_symbols(tree: ast.AST) -> set[str]:
    """Collect the ``manim`` symbols referenced by ``tree`` for the light check.

    The walk is deliberately narrow — it resolves only the two referencing
    patterns a generated scene file realistically uses, and never tries to
    evaluate arbitrary expressions:

    * ``from manim import X, Y`` — each imported name ``X``/``Y`` is a referenced
      symbol. ``from manim import *`` cannot be checked symbol-by-symbol, so it
      is treated as *allowed* and contributes nothing to check (documented).
    * ``import manim`` / ``import manim as m`` — binds a module alias; any
      ``alias.Attr`` access (e.g. ``manim.Circle`` or ``m.Circle``) contributes
      ``Attr`` as a referenced symbol.

    Names imported from any other module, or attributes of anything that is not
    a known ``manim`` alias, are ignored. The result is the set of top-level
    ``manim`` symbol names to verify against the introspected API surface.
    """
    referenced: set[str] = set()
    # Module aliases that point at `manim` (handles `import manim` and
    # `import manim as m`); attribute accesses on these are checkable.
    manim_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "manim":
                for alias in node.names:
                    if alias.name == "*":
                        # Star import: cannot enumerate what it pulls in, so it
                        # is tolerated and skipped (documented in the design).
                        continue
                    referenced.add(alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "manim":
                    manim_aliases.add(alias.asname or alias.name)

    if manim_aliases:
        for node in ast.walk(tree):
            # `manim.Circle` → Attribute(value=Name(id="manim"), attr="Circle").
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in manim_aliases
            ):
                referenced.add(node.attr)

    return referenced


def _collect_latex_backed_usage(tree: ast.AST) -> set[str]:
    """Return the LaTeX-backed manim symbols actually *used* in ``tree``.

    Unlike :func:`_collect_referenced_manim_symbols`, this does NOT rely on
    explicit named imports: generated scenes almost always use
    ``from manim import *``, which that collector deliberately tolerates and
    skips. The LaTeX guard, however, must catch a star-imported ``Integer(...)``
    just as surely as a ``manim.Integer(...)`` attribute access, because either
    one shells out to ``latex`` at render time.

    So the walk looks for any bare ``Name`` (e.g. ``Integer``) or module
    ``Attribute`` (e.g. ``manim.Integer`` / ``m.Integer``) whose symbol is in
    :data:`_LATEX_BACKED_SYMBOLS`. This can over-match if the model rebinds one
    of those names to something unrelated, but that is vanishingly unlikely and
    the failure mode (a clear, actionable repair message) is cheap and safe.
    """
    manim_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "manim":
                    manim_aliases.add(alias.asname or alias.name)

    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _LATEX_BACKED_SYMBOLS:
            used.add(node.id)
        elif (
            isinstance(node, ast.Attribute)
            and node.attr in _LATEX_BACKED_SYMBOLS
            and isinstance(node.value, ast.Name)
            and node.value.id in manim_aliases
        ):
            used.add(node.attr)

    return used


def _collect_bound_names(tree: ast.AST) -> set[str]:
    """Collect every name the module binds anywhere (a conservative superset).

    Scope is intentionally flattened: we gather all names introduced by
    imports, ``def``/``class`` statements, assignments, ``for``/``with``/
    comprehension targets, function parameters, walrus operators, exception
    handlers, and global/nonlocal declarations across the whole tree. Flattening
    across scopes only makes the set LARGER, which keeps the undefined-name
    check conservative: it may miss a genuinely undefined name, but it will
    never flag a name the author did bind somewhere. That one-sided error is the
    safe direction for a guard that gates the repair loop.
    """
    bound: set[str] = set()

    def _add_target(target: ast.AST) -> None:
        # Assignment / for / with targets can nest tuples and lists.
        if isinstance(target, ast.Name):
            bound.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                _add_target(elt)
        elif isinstance(target, ast.Starred):
            _add_target(target.value)
        # Attribute/Subscript targets (self.x, a[0]) bind no new top-level name.

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                # `import a.b.c` binds `a`; `import a.b as c` binds `c`.
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                _add_target(t)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _add_target(node.target)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _add_target(item.optional_vars)
        elif isinstance(node, (ast.comprehension,)):
            _add_target(node.target)
        elif isinstance(node, ast.NamedExpr):
            _add_target(node.target)
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                bound.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        elif isinstance(node, ast.arguments):
            for arg in (
                *node.posonlyargs,
                *node.args,
                *node.kwonlyargs,
                node.vararg,
                node.kwarg,
            ):
                if arg is not None:
                    bound.add(arg.arg)

    return bound


def _collect_unbound_manim_names(tree: ast.AST, surface: frozenset[str]) -> set[str]:
    """Return manim symbols USED in load context but never bound in the module.

    This catches the common codegen defect of an incomplete explicit import
    list (e.g. the model imports ``DOWN`` but references ``UP``): the name is a
    real manim symbol, so it is not a typo the API-surface check can see, yet it
    is undefined at runtime and the render dies with ``NameError``. We flag any
    ``Name`` loaded whose id is in the installed manim ``surface`` but is not
    bound anywhere in the module and is not a Python builtin. A ``from manim
    import *`` makes everything in the surface available, so when a star import
    is present nothing can be unbound and this returns empty.
    """
    # A star import from manim means every surface symbol is in scope.
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "manim":
            if any(alias.name == "*" for alias in node.names):
                return set()

    bound = _collect_bound_names(tree)
    builtin_names = set(dir(builtins))

    used: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in surface
            and node.id not in bound
            and node.id not in builtin_names
        ):
            used.add(node.id)

    return used


def static_checks(
    animation_path: Path,
    api_surface: frozenset[str] | None = None,
) -> StaticCheckResult:
    """Run syntax + light Manim symbol checks over ``animation_path`` (Req 3.1).

    Three deterministic stages, in order, each short-circuiting on the first
    failure so the repair loop gets a precise phase + detail (Req 3.5):

    1. **Parse** — read the source and ``ast.parse`` it; a ``SyntaxError`` fails
       the pass with the error text.
    2. **Compile** — ``py_compile.compile(..., doraise=True)`` to catch errors
       the parser alone does not surface; a ``PyCompileError`` fails the pass.
    3. **Symbols** — walk the parsed tree for referenced ``manim`` symbols (see
       :func:`_collect_referenced_manim_symbols`) and assert each exists in the
       introspected API surface. The check passes *iff* every referenced symbol
       is present; otherwise it fails naming the missing symbol(s) (Req 2.2).

    ``api_surface`` defaults to :func:`introspect_manim_api` so callers get the
    installed version's surface for free; tests may inject a surface to exercise
    the symbol check in isolation. The whole pass is timed and must complete
    within :data:`STATIC_CHECK_BUDGET_S` (30 s, Req 3.1); the stdlib operations
    here are effectively instantaneous, so that budget is a generous upper
    bound rather than a figure they approach.
    """
    start = time.monotonic()

    def _elapsed() -> float:
        return time.monotonic() - start

    # 1. Parse. Read the source first so a missing/unreadable file surfaces as
    #    a clear failure rather than an unexpected exception.
    try:
        source = animation_path.read_text(encoding="utf-8")
    except OSError as exc:
        return StaticCheckResult(
            ok=False,
            phase="parse",
            detail=f"Could not read animation source {animation_path}: {exc}",
            elapsed_s=_elapsed(),
        )

    try:
        tree = ast.parse(source, filename=str(animation_path))
    except SyntaxError as exc:
        return StaticCheckResult(
            ok=False,
            phase="parse",
            detail=f"Syntax error in generated code: {exc}",
            elapsed_s=_elapsed(),
        )

    # 2. Compile. `py_compile` catches a few errors (e.g. certain encoding or
    #    compile-stage issues) that a bare `ast.parse` does not, and mirrors how
    #    the sandbox will load the module.
    try:
        py_compile.compile(str(animation_path), doraise=True)
    except py_compile.PyCompileError as exc:
        return StaticCheckResult(
            ok=False,
            phase="compile",
            detail=f"Compilation failed: {exc.msg}",
            elapsed_s=_elapsed(),
        )

    # 3. Light Manim symbol check against the introspected API surface (Req 2.2).
    surface = api_surface if api_surface is not None else introspect_manim_api()
    referenced = _collect_referenced_manim_symbols(tree)
    missing = sorted(referenced - surface)
    if missing:
        names = ", ".join(missing)
        return StaticCheckResult(
            ok=False,
            phase="symbols",
            detail=(
                "Generated code references manim symbol(s) absent from the "
                f"installed API surface: {names}"
            ),
            elapsed_s=_elapsed(),
            missing_symbols=tuple(missing),
        )

    # 3b. Undefined-name guard: a real manim symbol that is USED but never
    #     imported (common with incomplete explicit import lists, e.g. importing
    #     DOWN but referencing UP) passes the API-surface check yet dies at
    #     render with NameError. Catch it statically and route it to the repair
    #     loop with the exact missing name(s).
    unbound = sorted(_collect_unbound_manim_names(tree, surface))
    if unbound:
        names = ", ".join(unbound)
        return StaticCheckResult(
            ok=False,
            phase="symbols",
            detail=(
                "Generated code uses manim symbol(s) that are never imported "
                f"(NameError at render time): {names}. Import them from manim "
                "(prefer `from manim import *`) before use."
            ),
            elapsed_s=_elapsed(),
            missing_symbols=tuple(unbound),
        )

    # 4. LaTeX-dependency guard: when no TeX toolchain is on PATH, any
    #    LaTeX-backed mobject (Tex/MathTex and the numeric mobjects built on
    #    them) would raise FileNotFoundError('latex') at render time. Catch it
    #    here at the fast static stage and feed it to the repair loop with a
    #    clear, actionable message instead of burning a full render attempt.
    if not latex_available():
        used_latex = sorted(_collect_latex_backed_usage(tree))
        if used_latex:
            names = ", ".join(used_latex)
            return StaticCheckResult(
                ok=False,
                phase="symbols",
                detail=(
                    "No LaTeX toolchain is installed, but the generated code "
                    f"uses LaTeX-backed mobject(s): {names}. Replace them with "
                    "Text/MarkupText (format numbers with Python f-strings), or "
                    "install a TeX distribution (e.g. `brew install basictex`)."
                ),
                elapsed_s=_elapsed(),
                missing_symbols=tuple(used_latex),
            )

    return StaticCheckResult(
        ok=True,
        phase="ok",
        detail="Static checks passed: syntax, compilation, and manim symbols.",
        elapsed_s=_elapsed(),
    )


# --------------------------------------------------------------------------- #
# Restricted-subprocess sandbox (Req 3.2, 3.7, 3.9, 7.6)
# --------------------------------------------------------------------------- #
# The generated animation is *untrusted* code produced by the LLM. We execute
# it as a hardened child process — NOT a container — that renders the silent
# video with Manim. The hardening is spelled out in design.md and consists of
# four properties, each enforced here:
#
#   1. Fixed argument LIST (never a shell string): the generated file is
#      referenced by path and passed as an argv element, so there is no shell
#      to interpolate it into and nothing to quote/escape (Req 7.6).
#   2. Scrubbed environment from an explicit allowlist: `env` is built from
#      scratch and only known-safe keys are copied from the parent environment.
#      OPENROUTER_API_KEY and anything else that is not on the allowlist CANNOT
#      leak into the render — rendering needs no credentials (Req 3.7).
#   3. CWD confinement: `cwd=job_root` so Manim writes its media tree inside the
#      job directory; no unrestricted filesystem access is granted (Req 3.7).
#   4. Timeout + process-group kill: launched with `start_new_session=True` so
#      the child leads its own process group; on a 300 s wall-clock timeout the
#      WHOLE group is killed (SIGTERM then SIGKILL) so Manim's internal FFmpeg
#      child dies with it, and a timeout failure is recorded (Req 3.9).
#
# No part of this references a Docker socket (Req 3.7): it is a plain subprocess.

import signal  # noqa: E402  (grouped with the sandbox helpers below)
import subprocess  # noqa: E402
import sys  # noqa: E402

# The wall-clock ceiling for a single render. On expiry the process group is
# killed and the attempt is recorded as a timeout (Req 3.9).
SANDBOX_TIMEOUT_S = 300

# The low-quality render flag (Req 3.3): Manim's `-ql` produces a small, fast
# 480p15 preview. The quality flag is a parameter so a caller can override it,
# but it is ALWAYS a single fixed argv token, never user-controlled free text.
DEFAULT_QUALITY_FLAG = "-ql"

# The ONLY environment keys the render subprocess is allowed to inherit. Every
# key here is justified; anything NOT here (notably OPENROUTER_API_KEY and any
# other secret) is excluded by construction so secrets can never reach the
# untrusted render (Req 3.7):
#
#   PATH        - so the interpreter can find `ffmpeg`/`ffprobe`; Manim shells
#                 out to FFmpeg internally during rendering, so FFmpeg MUST be
#                 discoverable on the passed PATH (design.md).
#   HOME        - Manim/Matplotlib and other libs read HOME to locate caches and
#                 config; without it they may fail or write to unexpected places.
#   TMPDIR      - temp-file location used by the interpreter and FFmpeg.
#   LANG,       - locale vars keep text/encoding behaviour deterministic across
#   LC_ALL,       hosts (e.g. UTF-8 output from child tools).
#   LC_CTYPE
#   PYTHONPATH  - preserved so `python -m manim` resolves the same packages the
#                 parent venv exposes (the venv may rely on it).
#   SYSTEMROOT, - Windows-only: the C runtime/socket layer needs these to start
#   PATHEXT       a Python child at all. Harmless (and absent) on POSIX.
#
# None of these can carry an OpenRouter credential, and the key is never added.
_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "PYTHONPATH",
    "SYSTEMROOT",
    "PATHEXT",
)

# A sane fallback PATH used only if the parent environment somehow has no PATH
# set, so FFmpeg/ffprobe remain discoverable for the render (design.md).
_FALLBACK_PATH = "/usr/local/bin:/usr/bin:/bin"


@dataclass(frozen=True)
class SandboxResult:
    """Outcome of one restricted-subprocess render.

    ``returncode`` is the child's exit status (``None`` when the run timed out
    before exiting). ``stdout``/``stderr`` are the captured streams — ``stderr``
    is what the repair loop consumes on failure (Req 3.5). ``timed_out`` is
    ``True`` iff the 300 s wall-clock budget was exceeded and the process group
    was killed, which the caller records as a timeout failure (Req 3.9).
    """

    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool


def build_render_command(
    animation_path: Path,
    scene_name: str,
    *,
    quality: str = DEFAULT_QUALITY_FLAG,
    resolution: tuple[int, int] | None = None,
    fps: float | None = None,
    output_file: str | None = None,
    media_dir: Path | None = None,
) -> list[str]:
    """Build the Manim render command as a fixed ARGUMENT LIST (Req 7.6).

    Returns ``[sys.executable, "-m", "manim", "render", ...]`` — a plain
    ``list[str]`` with no shell involved. The untrusted generated file is
    referenced only by its filesystem path as a single argv element; it is NEVER
    interpolated into a shell command string, so there is nothing for a shell to
    re-parse and no quoting to get wrong (Req 7.6). ``sys.executable`` is used so
    the render runs under the exact interpreter (and venv) driving the pipeline.

    When ``resolution``/``fps`` are given they are passed through Manim's
    ``-r W,H`` and ``--fps`` flags so the rendered video matches the configured
    output size and frame rate (Req 3.3) rather than the quality preset's
    defaults. ``output_file`` sets Manim's ``-o`` output filename and
    ``--format mp4`` fixes the container, so the produced file name is
    predictable; ``media_dir`` sets ``--media_dir`` so Manim's output tree is
    confined under the job directory. Every value is appended as its own fixed
    argv token (numbers formatted by us), never a shell fragment.
    """
    command = [
        sys.executable,
        "-m",
        "manim",
        "render",
        quality,
    ]
    if media_dir is not None:
        command += ["--media_dir", str(media_dir)]
    if resolution is not None:
        width, height = resolution
        command += ["-r", f"{int(width)},{int(height)}"]
    if fps is not None:
        command += ["--fps", _format_fps(fps)]
    if output_file is not None:
        command += ["--format", "mp4", "-o", output_file]
    command += [str(animation_path), scene_name]
    return command


def _format_fps(fps: float) -> str:
    """Format ``fps`` as a compact argv token (integers lose the trailing .0)."""
    return str(int(fps)) if float(fps).is_integer() else repr(float(fps))


def build_scrubbed_env(source_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build the scrubbed subprocess environment from the explicit allowlist (Req 3.7).

    The returned mapping is constructed FROM SCRATCH: only keys in
    :data:`_ENV_ALLOWLIST` are copied from ``source_env`` (defaulting to the
    real :data:`os.environ`). Every other variable — in particular
    ``OPENROUTER_API_KEY`` and anything else secret — is excluded by
    construction, because the render needs no network and no credentials
    (Req 3.7). ``PATH`` is always present (falling back to a sane default) so
    the interpreter and Manim can still locate ``ffmpeg``/``ffprobe``.

    ``source_env`` is injectable so tests can assert, over an environment that
    deliberately contains secrets, that none of them survive into the result.
    """
    env_in: dict[str, str] = dict(os.environ if source_env is None else source_env)

    scrubbed: dict[str, str] = {}
    for key in _ENV_ALLOWLIST:
        value = env_in.get(key)
        if value is not None:
            scrubbed[key] = value

    # Guarantee a PATH so FFmpeg/ffprobe stay discoverable even if the parent
    # environment had none (design.md: FFmpeg must be on the passed PATH).
    if not scrubbed.get("PATH"):
        scrubbed["PATH"] = _FALLBACK_PATH

    return scrubbed


# A sandbox runner maps (command, cwd, env, timeout) to a SandboxResult. This
# is the single seam the real `subprocess` call lives behind, so unit tests
# inject a FAKE that simulates success/failure/timeout WITHOUT ever spawning a
# real Manim process.
SandboxRunner = Callable[[list[str], Path, dict[str, str], int], "SandboxResult"]


def _default_sandbox_runner(
    command: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_s: int,
) -> SandboxResult:
    """Run ``command`` as the real hardened child process (Req 3.2, 3.7, 3.9).

    Launches the render with ``start_new_session=True`` so the child leads its
    own process group, with ``cwd`` confined to the job directory and the
    scrubbed ``env``, capturing stdout/stderr as text. On a wall-clock timeout
    the ENTIRE process group is terminated — SIGTERM first, then SIGKILL — so
    Manim's internal FFmpeg child cannot outlive the render, and the result is
    flagged ``timed_out`` (Req 3.9). No shell is used and no Docker socket is
    referenced (Req 7.6, 3.7).
    """
    process = subprocess.Popen(  # noqa: S603 - fixed argv list, no shell (Req 7.6)
        command,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,  # own process group for group-kill (Req 3.9)
    )

    try:
        stdout, stderr = process.communicate(timeout=timeout_s)
        return SandboxResult(
            returncode=process.returncode,
            stdout=stdout or "",
            stderr=stderr or "",
            timed_out=False,
        )
    except subprocess.TimeoutExpired:
        # Kill the whole group (SIGTERM then SIGKILL) so Manim's FFmpeg child
        # dies with the render, then drain whatever output exists (Req 3.9).
        _kill_process_group(process)
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover - defensive drain
            stdout, stderr = "", ""
        return SandboxResult(
            returncode=process.returncode,
            stdout=stdout or "",
            stderr=stderr or "",
            timed_out=True,
        )


def _kill_process_group(process: "subprocess.Popen[str]") -> None:
    """Terminate the child's whole process group: SIGTERM, then SIGKILL (Req 3.9).

    Because the child was started with ``start_new_session=True`` it is the
    leader of its own group, so signalling the group reaches Manim AND the
    FFmpeg child it spawned. SIGTERM is tried first for a clean exit; if the
    group has not reaped within a short grace window, SIGKILL forces it down.
    Missing-process / unsupported-platform errors are swallowed so cleanup can
    never mask the timeout we are already reporting.
    """
    try:
        pgid = os.getpgid(process.pid)
    except (ProcessLookupError, OSError):  # pragma: no cover - already gone
        return

    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, OSError):  # pragma: no cover - already gone
        return

    try:
        process.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass

    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, OSError):  # pragma: no cover - already gone
        return


def run_render_sandbox(
    animation_path: Path,
    job_root: Path,
    scene_name: str,
    *,
    timeout_s: int = SANDBOX_TIMEOUT_S,
    quality: str = DEFAULT_QUALITY_FLAG,
    resolution: tuple[int, int] | None = None,
    fps: float | None = None,
    output_file: str | None = None,
    media_dir: Path | None = None,
    runner: SandboxRunner | None = None,
) -> SandboxResult:
    """Render the untrusted animation inside the restricted sandbox (Req 3.2, 3.7, 3.9, 7.6).

    Composes the three hardened pieces and executes them:

    * :func:`build_render_command` — a fixed argv list referencing the generated
      file by path, never a shell string (Req 7.6).
    * :func:`build_scrubbed_env` — an allowlist-only environment with every
      secret (notably ``OPENROUTER_API_KEY``) excluded (Req 3.7).
    * the ``runner`` — by default :func:`_default_sandbox_runner`, which launches
      the child in its own process group under ``cwd=job_root``, enforces the
      300 s wall-clock ``timeout_s``, and kills the whole group on expiry so
      Manim's FFmpeg child dies too (Req 3.9).

    ``runner`` is injectable so unit tests exercise the composition and the
    timeout/success contracts WITHOUT spawning a real Manim process. Returns a
    :class:`SandboxResult` carrying the return code, captured stdout/stderr (fed
    to the repair loop on failure), and ``timed_out``.

    Path handling: the child runs with ``cwd=job_root``, so the animation file
    argument and ``--media_dir`` are resolved to ABSOLUTE paths here. Passing
    relative paths would make Manim re-resolve them against ``cwd`` and nest a
    second copy of the job directory (e.g.
    ``artifacts/<job>/artifacts/<job>/animation.py``), which then "disappears".
    Resolving to absolute makes Manim read/write exactly the intended paths.
    """
    abs_animation_path = Path(animation_path).resolve()
    abs_job_root = Path(job_root).resolve()
    abs_media_dir = Path(media_dir).resolve() if media_dir is not None else None
    command = build_render_command(
        abs_animation_path,
        scene_name,
        quality=quality,
        resolution=resolution,
        fps=fps,
        output_file=output_file,
        media_dir=abs_media_dir,
    )
    env = build_scrubbed_env()
    execute = runner if runner is not None else _default_sandbox_runner
    return execute(command, abs_job_root, env, timeout_s)


# --------------------------------------------------------------------------- #
# Media validation via ffprobe (Req 3.3, 3.4, 3.8)
# --------------------------------------------------------------------------- #
# After the sandbox renders `video_silent.mp4`, the output is validated against
# the configured target: it must exist, decode as a video, match the configured
# resolution EXACTLY (0 px delta), match the configured frame rate within
# 0.1 fps, and match the expected duration within 0.5 s. Each of these five
# checks is recorded as a pass/fail `RenderCheck` carrying the measured vs
# expected values, and the full list is persisted into `render_report.json`
# (Req 3.4, 3.8).
#
# ffprobe is TRUSTED first-party tooling (unlike the Manim render), so it is
# invoked directly — but always as an ARGUMENT LIST, never a shell string
# (Req 7.6). The raw ffprobe call lives behind a single monkeypatchable seam
# (`_probe_media`) so unit tests exercise every tolerance branch by returning
# canned metadata WITHOUT spawning a real ffprobe (Req 13.4).

import json  # noqa: E402  (grouped with the media-validation helpers below)
import shutil  # noqa: E402

from vg.models import RenderCheck, RenderReport, RenderResult  # noqa: E402

# How ffprobe reads the output: 0 px resolution delta, 0.1 fps tolerance, and
# 0.5 s duration tolerance (Req 3.4). These are the rule's fixed defaults; the
# resolution delta is intentionally not a parameter because the requirement is
# an exact match.
DEFAULT_FPS_TOLERANCE = 0.1
DEFAULT_DURATION_TOLERANCE_S = 0.5

# Minimum acceptable video duration for the sanity lower-bound duration check
# used when no authoritative target length is known (expected_duration_s=None).
# A real animation is at least ~half a second; anything shorter indicates an
# empty/broken render. The exact narration/video length agreement is enforced
# later at assembly via sync_tolerance_s, not here.
_MIN_VIDEO_DURATION_S = 0.5

# A tiny slack added when comparing against the tolerance so a measurement that
# sits EXACTLY on the boundary (e.g. 30.1 fps against a 30.0 target with a 0.1
# tolerance) counts as "within" despite binary floating-point representation
# error (abs(30.1 - 30.0) evaluates to 0.1000000000000014). "within 0.1 fps"
# in the requirement means <= 0.1, so the boundary must pass (Req 3.4).
_TOLERANCE_EPSILON = 1e-9

# Stable check names recorded in render_report.json so downstream consumers
# (task 7.9's repair loop and the report writer) can key off them.
CHECK_EXISTS = "exists"                 # output file present on disk (Req 3.4)
CHECK_DECODES = "decodes"               # ffprobe reads it and finds a video stream (Req 3.4)
CHECK_RESOLUTION = "resolution"         # width AND height exact, 0 px delta (Req 3.4)
CHECK_FPS = "fps"                       # |measured - expected| <= 0.1 (Req 3.4)
CHECK_DURATION = "duration"             # |measured - expected| <= 0.5 s (Req 3.4)


@dataclass(frozen=True)
class MediaProbe:
    """Parsed, decode-relevant facts read from a video file by ffprobe.

    ``ok`` is ``True`` only when ffprobe ran, parsed, and found at least one
    video stream — i.e. the file decodes as video. When ``ok`` is ``False`` the
    numeric fields are ``None`` and ``detail`` carries a human-readable reason
    (ffprobe missing, non-zero exit, timeout, unparseable output, or no video
    stream) that the "decodes" check records as its measured value (Req 3.8).
    """

    ok: bool
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    duration_s: float | None = None
    detail: str = ""


def _parse_frame_rate(raw: object) -> float | None:
    """Parse an ffprobe frame-rate field like ``"30/1"`` into a float.

    ffprobe reports ``avg_frame_rate``/``r_frame_rate`` as a rational string
    ``"num/den"`` (e.g. ``"30/1"`` or ``"30000/1001"``). A bare number string
    (``"30"``) is also accepted. Returns ``None`` for a missing field, a zero
    denominator (``"0/0"`` means "unknown" in ffprobe), or anything that does
    not parse as a rational.
    """
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if "/" in text:
        num_str, _, den_str = text.partition("/")
        try:
            num = float(num_str)
            den = float(den_str)
        except (TypeError, ValueError):
            return None
        if den == 0:
            return None
        return num / den
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _probe_media(video_path: Path, timeout_s: int = 60) -> MediaProbe:
    """Read width/height/fps/duration from ``video_path`` via ffprobe (Req 3.4).

    This is the single monkeypatchable SEAM the real ffprobe call lives behind:
    unit tests replace it with a function returning a canned :class:`MediaProbe`
    so no real ffprobe is ever spawned (Req 13.4). ffprobe is invoked as an
    ARGUMENT LIST (never a shell string, Req 7.6) and reads container/stream
    metadata rather than fully decoding, so it stays fast even for large files.

    Returns a :class:`MediaProbe` with ``ok=True`` and the measured values when
    ffprobe succeeds and the file carries at least one video stream. Returns
    ``ok=False`` with a ``detail`` reason when ffprobe is unavailable, fails,
    times out, produces unparseable output, or the file has no video stream —
    which the "decodes" check records as a failure (Req 3.8).
    """
    if shutil.which("ffprobe") is None:
        return MediaProbe(ok=False, detail="ffprobe is not available on PATH")
    try:
        completed = subprocess.run(  # noqa: S603 - fixed argv list, no shell (Req 7.6)
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "v:0",             # first video stream only
                "-show_entries",
                "stream=width,height,avg_frame_rate,r_frame_rate:format=duration",
                "-of", "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,                        # metadata read; bounded
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return MediaProbe(ok=False, detail=f"ffprobe did not complete: {exc}")
    if completed.returncode != 0:
        return MediaProbe(
            ok=False,
            detail=f"ffprobe exited {completed.returncode}: {(completed.stderr or '').strip()}",
        )
    try:
        probed = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError:
        return MediaProbe(ok=False, detail="ffprobe output did not parse as JSON")

    streams = probed.get("streams") or []
    if not streams:
        return MediaProbe(ok=False, detail="no video stream found")
    stream = streams[0]

    width = stream.get("width")
    height = stream.get("height")
    # Prefer avg_frame_rate (the real average) and fall back to r_frame_rate.
    fps = _parse_frame_rate(stream.get("avg_frame_rate")) or _parse_frame_rate(
        stream.get("r_frame_rate")
    )
    raw_duration = (probed.get("format") or {}).get("duration")
    try:
        duration_s = float(raw_duration) if raw_duration is not None else None
    except (TypeError, ValueError):
        duration_s = None

    return MediaProbe(
        ok=True,
        width=int(width) if width is not None else None,
        height=int(height) if height is not None else None,
        fps=fps,
        duration_s=duration_s,
    )


def validate_silent_video(
    video_path: Path,
    expected_width: int,
    expected_height: int,
    expected_fps: float,
    expected_duration_s: float | None,
    *,
    fps_tolerance: float = DEFAULT_FPS_TOLERANCE,
    duration_tolerance_s: float = DEFAULT_DURATION_TOLERANCE_S,
    probe: Callable[[Path], MediaProbe] | None = None,
    strict_dimensions: bool = True,
) -> list[RenderCheck]:
    """Validate the rendered ``video_silent.mp4`` and return per-check results (Req 3.4, 3.8).

    Runs the five media checks of Requirement 3.4 against ``video_path`` and
    returns a list of :class:`~vg.models.RenderCheck`, one per check, EACH
    recording the measured vs expected value (Req 3.8). The checks, in order:

    1. **exists** — the output file is present on disk.
    2. **decodes** — ffprobe reads the file and finds a video stream (Req 3.4).
    3. **resolution** — measured ``width`` AND ``height`` equal the expected
       values EXACTLY (0 px delta, Req 3.4).
    4. **fps** — ``|measured - expected| <= fps_tolerance`` (0.1 by default).
    5. **duration** — ``|measured - expected| <= duration_tolerance_s`` (0.5 s
       by default).

    The expected ``width``/``height``/``fps`` come from
    :class:`~vg.models.Config` (``render_width``, ``render_height``,
    ``render_fps``); the ``expected_duration_s`` is passed in by the caller
    (derived from the storyboard/animation timing) — it is a parameter rather
    than config because the target length is a property of the specific script,
    not a global setting.

    When the file is missing, the "exists" check fails and the four
    ffprobe-dependent checks are recorded as failed with ``"n/a (file missing)"``
    measured values — no ffprobe is run (Req 3.8). When the file exists but does
    not decode (ffprobe failure / no video stream), the "decodes" check fails
    with the reason and the resolution/fps/duration checks are recorded failed
    with ``"n/a (did not decode)"`` (Req 3.8). This way every one of the five
    checks is always present in the returned list, so ``render_report.json`` is
    complete regardless of how early validation fails.

    ``probe`` is the ffprobe seam; it defaults to :func:`_probe_media` and is
    injectable so unit tests exercise every tolerance branch with canned
    metadata and no real ffprobe (Req 13.4).

    How task 7.9 consumes this: the ``test_and_render`` repair loop calls this
    after a successful render, then calls :func:`build_render_report` /
    :func:`write_render_report` with the returned checks. If ``all(c.passed ...)``
    is false, the loop treats validation as failed for that attempt, feeds the
    failing check details back into the next repair, and only reports success
    once every check passes.
    """
    do_probe = probe if probe is not None else _probe_media
    checks: list[RenderCheck] = []
    # The "expected duration" label shown on error-path checks; None means the
    # sanity lower-bound (no authoritative target length), so it is formatted
    # specially rather than as a fixed number (which would crash on None).
    duration_expected_label = (
        f">= {_MIN_VIDEO_DURATION_S:g}s (non-empty)"
        if expected_duration_s is None
        else f"{expected_duration_s:g}s (+/-{duration_tolerance_s:g}s)"
    )

    # --- Check 1: exists (Req 3.4) ---
    exists = video_path.is_file()
    checks.append(
        RenderCheck(
            name=CHECK_EXISTS,
            passed=exists,
            expected="file present",
            measured="present" if exists else "missing",
        )
    )
    if not exists:
        # No file to probe: record the remaining checks as failed with explicit
        # measured values so the report is still complete (Req 3.8).
        for name, expected in (
            (CHECK_DECODES, "decodes as video"),
            (CHECK_RESOLUTION, f"{expected_width}x{expected_height}"),
            (CHECK_FPS, f"{expected_fps:g}"),
            (CHECK_DURATION, duration_expected_label),
        ):
            checks.append(
                RenderCheck(name=name, passed=False, expected=expected, measured="n/a (file missing)")
            )
        return checks

    # --- Check 2: decodes (ffprobe succeeds + has a video stream) (Req 3.4) ---
    media = do_probe(video_path)
    checks.append(
        RenderCheck(
            name=CHECK_DECODES,
            passed=media.ok,
            expected="decodes as video",
            measured="decoded" if media.ok else (media.detail or "did not decode"),
        )
    )
    if not media.ok:
        # Could not read the media: the dimension/fps/duration checks cannot be
        # measured, so record each as failed with measured vs expected (Req 3.8).
        for name, expected in (
            (CHECK_RESOLUTION, f"{expected_width}x{expected_height}"),
            (CHECK_FPS, f"{expected_fps:g}"),
            (CHECK_DURATION, duration_expected_label),
        ):
            checks.append(
                RenderCheck(name=name, passed=False, expected=expected, measured="n/a (did not decode)")
            )
        return checks

    # --- Check 3: resolution exact, 0 px delta (Req 3.4) ---
    # In non-strict (preview) mode the output is intentionally low-res, so the
    # resolution check is informational and always passes; it is enforced only
    # on the final render (strict_dimensions=True).
    resolution_ok = (
        True if not strict_dimensions
        else (media.width == expected_width and media.height == expected_height)
    )
    measured_res = (
        f"{media.width}x{media.height}"
        if media.width is not None and media.height is not None
        else "unknown"
    )
    checks.append(
        RenderCheck(
            name=CHECK_RESOLUTION,
            passed=resolution_ok,
            expected=(
                f"{expected_width}x{expected_height}" if strict_dimensions
                else "any (preview)"
            ),
            measured=measured_res,
        )
    )

    # --- Check 4: fps within tolerance (Req 3.4) ---
    # Likewise relaxed in preview mode (native 480p15 renders at 15fps).
    fps_ok = (
        True if not strict_dimensions
        else (
            media.fps is not None
            and abs(media.fps - expected_fps) <= fps_tolerance + _TOLERANCE_EPSILON
        )
    )
    measured_fps = f"{media.fps:g}" if media.fps is not None else "unknown"
    checks.append(
        RenderCheck(
            name=CHECK_FPS,
            passed=fps_ok,
            expected=(
                f"{expected_fps:g} (+/-{fps_tolerance:g})" if strict_dimensions
                else "any (preview)"
            ),
            measured=measured_fps,
        )
    )

    # --- Check 5: duration (Req 3.4) ---
    # The storyboard does not encode an authoritative target length (the LLM
    # chooses run_time/wait freely), so an EXACT expected-duration match is not
    # meaningful at render time. Two modes:
    #   * expected_duration_s is None  -> SANITY lower-bound only: the video must
    #     decode to a real, non-trivial positive duration (>= _MIN_VIDEO_DURATION_S).
    #     This still catches a broken/empty render while allowing any legitimate
    #     length. The narration/video length match is enforced later at assembly
    #     (sync_tolerance_s), which is the correct place for duration agreement.
    #   * expected_duration_s is a number -> exact match within tolerance (used
    #     by tests / callers that DO have a known target).
    measured_duration = f"{media.duration_s:g}s" if media.duration_s is not None else "unknown"
    if expected_duration_s is None:
        duration_ok = (
            media.duration_s is not None and media.duration_s >= _MIN_VIDEO_DURATION_S
        )
    else:
        duration_ok = (
            media.duration_s is not None
            and abs(media.duration_s - expected_duration_s)
            <= duration_tolerance_s + _TOLERANCE_EPSILON
        )
    checks.append(
        RenderCheck(
            name=CHECK_DURATION,
            passed=duration_ok,
            expected=duration_expected_label,
            measured=measured_duration,
        )
    )

    return checks


def build_render_report(
    checks: list[RenderCheck],
    attempts: int,
    *,
    failed_phase: str | None = None,
    error_detail: str | None = None,
) -> RenderReport:
    """Assemble a :class:`~vg.models.RenderReport` from media-validation ``checks``.

    ``success`` is ``True`` only when every check passed AND no ``failed_phase``
    was supplied — so a validation-only call derives success from the checks,
    while the ``test_and_render`` loop (task 7.9) can force a failure phase
    (``"static"``, ``"render"``, ``"timeout"``, or ``"validation"``) with its
    own ``error_detail``. The ``attempts`` count (1..3, Req 3.5, 3.6) is passed
    through unchanged.
    """
    checks_passed = all(check.passed for check in checks) and bool(checks)
    success = checks_passed and failed_phase is None
    return RenderReport(
        success=success,
        attempts=attempts,
        checks=list(checks),
        failed_phase=failed_phase,
        error_detail=error_detail,
    )


def write_render_report(report: RenderReport, report_path: Path) -> Path:
    """Write ``report`` to ``report_path`` as ``render_report.json`` and return it.

    Serialises the Pydantic :class:`~vg.models.RenderReport` to indented JSON so
    the per-check pass/fail results (with measured vs expected) are persisted on
    disk (Req 3.4, 3.8). The ``test_and_render`` repair loop (task 7.9) calls
    this once per job to flush ``render_report.json`` into the job directory.
    """
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report_path


# --------------------------------------------------------------------------- #
# test_and_render repair loop (Req 3.5, 3.6, 3.9)
# --------------------------------------------------------------------------- #
# `test_and_render` is the Render_Module's orchestration: it wires the three
# already-implemented stages — static checks -> restricted-subprocess render ->
# ffprobe media validation — into a bounded repair loop and returns a typed
# `RenderResult`. The contract (design.md, Req 3.5, 3.6, 3.9):
#
#   * At MOST 2 repairs, i.e. a maximum of 3 total attempts (1 initial + 2
#     repairs). The loop stops early the moment an attempt produces a valid
#     video (Req 3.5).
#   * On a static-check OR render failure (non-zero sandbox exit) OR media-
#     validation failure, the captured stderr/detail is fed back to the LLM for
#     a focused REPAIR of animation.py, then the loop retries from static checks
#     (Req 3.5).
#   * A 300 s sandbox timeout is recorded as a `"timeout"` failed phase; the
#     sandbox already sets `timed_out` and kills the process group (Req 3.9).
#   * When repairs are exhausted without a valid video, a `RenderResult` is
#     returned recording the failed phase ("static" | "render" | "validation" |
#     "timeout"), an error description, and the exact attempt count (1..3,
#     Req 3.6). `render_report.json` is written (and preserved) in every case so
#     the per-check results survive the failure (Req 3.4, 3.8).
#
# The repair call is a SEAM (`CodeRepair`), mirroring the `CodeGenerator` seam
# `generate_animation_code` uses: it defaults to an LLM provider chat call and
# is injectable so the unit suite drives the loop with fakes and NO network
# (Req 13.4). The sandbox runner and ffprobe probe are likewise injectable so
# no real Manim/ffprobe ever runs under test.

# A code repairer maps (failure detail, current source) -> repaired source. It
# is the single seam the repair LLM call goes through; tests inject a FAKE that
# returns canned repaired source with no network and no real client (Req 13.4).
CodeRepair = Callable[[str, str], str]

# The silent-video artifact name the sandbox renders and ffprobe validates
# (Req 3.3, 10.2). It is resolved under the job/output directory.
VIDEO_SILENT_NAME = "video_silent.mp4"
RENDER_REPORT_NAME = "render_report.json"

# The maximum number of repair cycles and total attempts (Req 3.5). One initial
# attempt plus at most two repairs == three attempts.
MAX_REPAIRS = 2
MAX_ATTEMPTS = MAX_REPAIRS + 1

# Default expected duration (seconds) for the media duration check. ``None``
# means "no authoritative target length": the storyboard does not encode one and
# the LLM chooses run_time/wait freely, so the duration check falls back to a
# SANITY lower-bound (the video must decode to a real, non-trivial length) and
# the exact narration/video length agreement is enforced later at assembly via
# sync_tolerance_s. A caller that genuinely knows the target length may pass a
# number instead to get an exact-match check (Req 3.4).
DEFAULT_EXPECTED_DURATION_S: float | None = None


class SceneNameError(RuntimeError):
    """Raised when no Manim Scene class can be found in ``animation.py``.

    `test_and_render` needs a scene name to build the render command. When the
    caller does not supply one and no `class X(Scene)`-style definition can be
    parsed from the generated source, this is raised so the caller reports a
    clear failure rather than invoking Manim with a missing/guessed scene.
    """


# Base class names that mark a Manim scene. The generated file may subclass any
# of these (directly, as `class X(Scene)`), optionally via a `manim.` attribute
# (`class X(manim.Scene)`). The check is name-based rather than importing the
# untrusted module, so it is safe and fast (no code execution).
_MANIM_SCENE_BASES = frozenset(
    {
        "Scene",
        "MovingCameraScene",
        "ZoomedScene",
        "ThreeDScene",
        "SpecialThreeDScene",
        "VectorScene",
        "LinearTransformationScene",
    }
)


def extract_scene_name(animation_path: Path) -> str:
    """Return the name of the first Manim ``Scene`` subclass in ``animation_path``.

    The scene name is needed to build the render command
    (:func:`build_render_command` takes a ``scene_name``). Rather than demand it
    as a hand-supplied argument, we parse it from the generated source with
    ``ast`` — statically, WITHOUT importing or executing the untrusted module —
    by finding the first top-level ``class`` whose base list names a known Manim
    scene base (``Scene``, ``ThreeDScene``, ...), written either bare
    (``class X(Scene)``) or attribute-qualified (``class X(manim.Scene)``).

    Returns the class name of that first scene. Raises :class:`SceneNameError`
    when the file cannot be read/parsed or contains no recognizable scene class,
    so the caller can record a clear failure instead of guessing a name.

    Design choice: callers MAY override this by passing ``scene_name`` to
    :func:`test_and_render` directly; the AST parse is the default so the common
    case needs no extra bookkeeping and stays in sync with the generated file.
    """
    try:
        source = animation_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SceneNameError(
            f"Could not read animation source {animation_path}: {exc}"
        ) from exc
    try:
        tree = ast.parse(source, filename=str(animation_path))
    except SyntaxError as exc:
        raise SceneNameError(
            f"Could not parse animation source for a scene name: {exc}"
        ) from exc

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for base in node.bases:
            # Bare base: `class X(Scene)`.
            if isinstance(base, ast.Name) and base.id in _MANIM_SCENE_BASES:
                return node.name
            # Attribute-qualified base: `class X(manim.Scene)`.
            if isinstance(base, ast.Attribute) and base.attr in _MANIM_SCENE_BASES:
                return node.name

    raise SceneNameError(
        f"No Manim Scene subclass found in {animation_path}; cannot determine a "
        "scene to render."
    )


def build_repair_prompt(
    current_source: str,
    failure_detail: str,
    api_surface: frozenset[str],
    *,
    guidelines: str | None = None,
) -> str:
    """Build the focused REPAIR prompt from the failure detail + current source (Req 3.5).

    The repair LLM is asked to fix the SPECIFIC failure (a static-check error,
    the sandbox's captured stderr, or a media-validation mismatch) in the
    current ``animation.py`` and return corrected Python. The installed Manim
    API surface is embedded so the repair cannot introduce symbols absent from
    the installed version (Req 2.2), mirroring the generation prompt. The model
    is told to return ONLY source — no fences, no commentary.
    """
    api_list = ", ".join(sorted(api_surface))
    lines: list[str] = []
    lines.append(
        f"You are repairing a single Manim (Community v{EXPECTED_MANIM_VERSION}) "
        "scene file that failed to render. Fix ONLY what the failure below "
        "requires; do not add new technical content."
    )
    lines.append("HARD CONSTRAINTS:")
    lines.append(
        "1. Use ONLY manim symbols from the INSTALLED MANIM API SURFACE listed "
        "below; do not reference any symbol outside that set. Import manim with "
        "a single `from manim import *` so no used symbol is left unimported "
        "(a 'NameError: name X is not defined' means X - e.g. a constant like "
        "UP/DOWN/LEFT/RIGHT/ORIGIN - was used but not imported) (Req 2.2)."
    )
    lines.append("2. Output ONLY the corrected Python source - no markdown fences, no commentary.")
    if not latex_available():
        # Mirror the generation constraint: a render that failed with a missing
        # `latex` must be repaired by removing LaTeX-backed mobjects, not by
        # retrying them.
        lines.append(
            "3. No LaTeX is available: DO NOT use Tex, MathTex, Integer, "
            "DecimalNumber, Variable, or MathTable. Replace any such mobject "
            "with Text/MarkupText (format numbers via Python f-strings). A "
            "'latex' FileNotFoundError means a LaTeX-backed mobject must be "
            "removed."
        )
    if guidelines and guidelines.strip():
        lines.append("\n=== CUSTOM ANIMATION GUIDELINES & STYLE CONSTRAINTS ===")
        lines.append(
            "Maintain compliance with these user-specified guidelines while fixing the failure:"
        )
        lines.append(guidelines.strip())
    lines.append("\n=== INSTALLED MANIM API SURFACE (only these symbols exist) ===")
    lines.append(api_list)
    lines.append("\n=== FAILURE TO FIX ===")
    lines.append(failure_detail)
    lines.append("\n=== CURRENT animation.py (repair this) ===")
    lines.append(current_source)
    lines.append("\nReturn the full corrected scene file now.")
    return "\n".join(lines)


def _default_code_repair(
    provider: object,
    config: Config,
    api_surface: frozenset[str],
    *,
    guidelines: str | None = None,
) -> CodeRepair:
    """Return a :data:`CodeRepair` backed by the LLM ``provider`` (Req 3.5).

    Like :func:`_default_code_generator`, this duck-types the concrete provider's
    low-level ``_create`` chat seam to issue a single repair request. Tests never
    reach this path — they inject their own ``repair`` callable — so no real
    client is constructed in the unit suite (Req 13.4).
    """
    create = getattr(provider, "_create", None)
    if not callable(create):
        raise AnimationCodegenError(
            "No code repairer available: the provider exposes no chat seam and "
            "no explicit `repair` callable was supplied."
        )

    def _repair(failure_detail: str, current_source: str) -> str:
        prompt = build_repair_prompt(
            current_source, failure_detail, api_surface, guidelines=guidelines
        )
        # Repair, like codegen, targets the dedicated code model.
        completion = _call_create(create, prompt, config)
        from vg.research import _get, _message_of  # noqa: PLC0415 - avoid import cycle

        message = _message_of(completion)
        content = _get(message, "content", None) or ""
        return str(content)

    return _repair


def _locate_rendered_mp4(media_dir: Path, scene_name: str) -> Path | None:
    """Find the final rendered mp4 Manim wrote under ``media_dir``.

    Manim's ``render`` writes the finished video to
    ``media/videos/<file>/<resolution>/<output>.mp4`` and keeps the per-scene
    build fragments under a ``partial_movie_files/`` subdirectory. This searches
    ``media_dir`` for mp4s, EXCLUDES anything under ``partial_movie_files``, and
    returns the best candidate — preferring a file whose stem matches the
    configured output name or the scene name, else the most recently modified
    final mp4. Returns ``None`` when no final mp4 exists (the caller then leaves
    ``video_silent.mp4`` absent so media validation reports the failure).
    """
    if not media_dir.is_dir():
        return None
    candidates = [
        path
        for path in media_dir.rglob("*.mp4")
        if "partial_movie_files" not in path.parts
    ]
    if not candidates:
        return None
    wanted = {Path(VIDEO_SILENT_NAME).stem, scene_name}
    preferred = [path for path in candidates if path.stem in wanted]
    pool = preferred or candidates
    # Most recently modified final mp4 is the one this render just produced.
    return max(pool, key=lambda path: path.stat().st_mtime)


def test_and_render(
    animation_path: Path,
    output_dir: Path,
    config: Config,
    *,
    preview: bool = False,
    provider: object | None = None,
    repair: CodeRepair | None = None,
    scene_name: str | None = None,
    expected_duration_s: float | None = DEFAULT_EXPECTED_DURATION_S,
    api_surface: frozenset[str] | None = None,
    sandbox_runner: SandboxRunner | None = None,
    probe: Callable[[Path], MediaProbe] | None = None,
    timeout_s: int = SANDBOX_TIMEOUT_S,
    guidelines: str | None = None,
) -> RenderResult:
    """Run the bounded static-check -> render -> validate repair loop (Req 3.5, 3.6, 3.9).

    Flow per attempt (at most :data:`MAX_ATTEMPTS` = 3 total; design.md):

    1. **Static checks** over the current ``animation.py`` via
       :func:`static_checks` (``ast.parse`` + ``py_compile`` + light symbol
       check, within 30 s, Req 3.1). On failure the phase is ``"static"``.
    2. On pass, **render** in the restricted sandbox via
       :func:`run_render_sandbox` (Req 3.2, 3.3). A 300 s wall-clock timeout is
       reported as the ``"timeout"`` phase (Req 3.9); a non-zero exit is the
       ``"render"`` phase.
    3. On a successful exit, **validate** ``video_silent.mp4`` via
       :func:`validate_silent_video` (Req 3.4). If any check fails the phase is
       ``"validation"``.

    On ANY failure the captured stderr / check detail is fed to the ``repair``
    seam to rewrite ``animation.py``, and the loop retries from static checks —
    at most twice (Req 3.5). On the first fully-passing attempt the loop returns
    a success :class:`~vg.models.RenderResult` recording ``attempts`` = the
    attempt number and ``output_path`` = the rendered video. When repairs are
    exhausted the returned result records ``success=False``, the ``failed_phase``,
    an ``error_detail``, and the exact ``attempts`` count (Req 3.6).

    ``render_report.json`` is written in every terminal case (success or
    exhaustion) and preserved on disk so the per-check results survive the
    failure (Req 3.4, 3.8).

    Seams for offline testing (Req 13.4): ``repair`` (defaults to an LLM chat
    call through ``provider``), ``sandbox_runner`` (defaults to the real
    hardened subprocess), and ``probe`` (defaults to the real ffprobe). The unit
    suite injects fakes for all three so no real Manim/ffprobe/network is
    touched. ``scene_name`` defaults to parsing the Scene class from
    ``animation.py`` via :func:`extract_scene_name`; ``expected_duration_s`` is a
    parameter because the target length is storyboard-derived, not global.
    """
    output_dir = Path(output_dir)
    video_path = output_dir / VIDEO_SILENT_NAME
    report_path = output_dir / RENDER_REPORT_NAME

    surface = api_surface if api_surface is not None else introspect_manim_api()
    width = int(config.render_width)
    height = int(config.render_height)
    fps = float(config.render_fps)

    effective_guidelines = guidelines
    if effective_guidelines is None:
        effective_guidelines = resolve_guidelines(None, base_dir=output_dir)

    # Resolve the repair seam once. If none is supplied and no provider can
    # generate, this raises up-front rather than mid-loop.
    repairer = (
        repair
        if repair is not None
        else _default_code_repair(provider, config, surface, guidelines=effective_guidelines)
    )

    # Terminal state carried across attempts so the final report/result reflect
    # the LAST attempt's outcome.
    checks: list[RenderCheck] = []
    failed_phase: str | None = None
    error_detail: str | None = None
    attempt = 0

    while attempt < MAX_ATTEMPTS:
        attempt += 1
        # Reset per-attempt failure bookkeeping; a clean pass leaves these unset.
        failed_phase = None
        error_detail = None

        # --- Stage 1: static checks (Req 3.1) --------------------------------
        static = static_checks(animation_path, surface)
        if not static.ok:
            failed_phase = "static"
            error_detail = static.detail
            # Media checks could not run this attempt; keep whatever the prior
            # attempt recorded cleared so the report reflects a static failure.
            checks = []
            if attempt < MAX_ATTEMPTS:
                _apply_repair(repairer, animation_path, error_detail)
                continue
            break

        # --- Stage 2: sandbox render (Req 3.2, 3.3, 3.9) ---------------------
        if scene_name is None:
            try:
                resolved_scene = extract_scene_name(animation_path)
            except SceneNameError as exc:
                # Treat an unresolvable scene as a static-phase failure: the
                # generated file is structurally unusable. Feed it to repair.
                failed_phase = "static"
                error_detail = str(exc)
                checks = []
                if attempt < MAX_ATTEMPTS:
                    _apply_repair(repairer, animation_path, error_detail)
                    continue
                break
        else:
            resolved_scene = scene_name

        # Render into a dedicated media dir under the job root, naming the
        # output so it is predictable. Two modes:
        #   * preview=True  -> fast `-ql` at Manim's native low resolution
        #     (480p15); used for the video approval gate so iteration is quick.
        #     We do NOT force -r/--fps here, so the preview is genuinely small.
        #   * preview=False -> the FINAL render, pinned to the configured
        #     resolution/fps via explicit `-r`/`--fps` (Req 3.3) for the output
        #     that is voiced over and assembled.
        # Use an ABSOLUTE media dir: the sandbox runs with cwd=output_dir, so a
        # relative --media_dir (e.g. "artifacts/<job>/media") would be resolved
        # by Manim RELATIVE TO cwd and nest a second copy of the job path
        # (artifacts/<job>/artifacts/<job>/media/...). Resolving to an absolute
        # path makes Manim write exactly where we then look for the output.
        render_media_dir = (output_dir / "media").resolve()
        # Clear any media/output from a PRIOR render (e.g. the low-res preview
        # before the final full-res render, or an earlier repair attempt) so the
        # relocation step cannot pick up a stale mp4 at the wrong resolution.
        # Manim writes each quality to its own subfolder (480p15/ vs 1080p30/),
        # so without this a later render would leave both and mtime-selection
        # could grab the old one.
        shutil.rmtree(render_media_dir, ignore_errors=True)
        if video_path.is_file():
            try:
                video_path.unlink()
            except OSError:  # pragma: no cover - best-effort cleanup
                pass
        sandbox = run_render_sandbox(
            animation_path,
            output_dir,
            resolved_scene,
            timeout_s=timeout_s,
            quality="-ql" if preview else "-qh",
            resolution=None if preview else (width, height),
            fps=None if preview else fps,
            output_file=Path(VIDEO_SILENT_NAME).stem,
            media_dir=render_media_dir,
            runner=sandbox_runner,
        )

        if sandbox.timed_out:
            failed_phase = "timeout"
            error_detail = (
                f"Sandbox render exceeded the {timeout_s}s budget and was "
                f"terminated. Captured stderr: {sandbox.stderr.strip()}"
            )
            checks = []
            if attempt < MAX_ATTEMPTS:
                _apply_repair(repairer, animation_path, error_detail)
                continue
            break

        if sandbox.returncode != 0:
            failed_phase = "render"
            error_detail = (
                f"Render subprocess exited {sandbox.returncode}. Captured "
                f"stderr: {sandbox.stderr.strip()}"
            )
            checks = []
            if attempt < MAX_ATTEMPTS:
                _apply_repair(repairer, animation_path, error_detail)
                continue
            break

        # --- Relocate Manim's output to the expected video_silent.mp4 -------
        # Manim writes to its own nested tree (media/videos/<file>/<res>/<out>.mp4)
        # under the media dir; the pipeline validates and assembles from
        # <job>/video_silent.mp4, so move the produced mp4 there. A real render
        # produces exactly one final mp4 (the per-scene partials live in a
        # partial_movie_files/ subdir, which we exclude). When a fake sandbox
        # runner already wrote video_silent.mp4 directly (unit tests), the file
        # is present and no relocation is needed.
        if not video_path.is_file():
            produced = _locate_rendered_mp4(render_media_dir, resolved_scene)
            if produced is not None:
                produced.replace(video_path)

        # --- Stage 3: media validation via ffprobe (Req 3.4, 3.8) ------------
        # The preview render is intentionally low-res (480p15), so only check
        # that it exists, decodes, and roughly matches the storyboard duration;
        # resolution/fps are enforced on the FINAL render (preview=False).
        checks = validate_silent_video(
            video_path,
            expected_width=width,
            expected_height=height,
            expected_fps=fps,
            expected_duration_s=expected_duration_s,
            probe=probe,
            strict_dimensions=not preview,
        )
        if all(check.passed for check in checks) and checks:
            # Success: write the (passing) report and return immediately so the
            # loop stops at this attempt (Req 3.5).
            report = build_render_report(checks, attempt)
            write_render_report(report, report_path)
            return RenderResult(
                success=True,
                output_path=video_path,
                checks=list(checks),
                attempts=attempt,
                failed_phase=None,
                error_detail=None,
            )

        # Validation failed: summarise the failing checks and feed them back.
        failed_phase = "validation"
        error_detail = _validation_failure_detail(checks)
        if attempt < MAX_ATTEMPTS:
            _apply_repair(repairer, animation_path, error_detail)
            continue
        break

    # Repairs exhausted (or a terminal failure on the last attempt): persist a
    # failure report and return a RenderResult recording phase + detail +
    # attempts (Req 3.6). The report is preserved on disk (Req 3.8).
    report = build_render_report(
        checks,
        attempt,
        failed_phase=failed_phase,
        error_detail=error_detail,
    )
    write_render_report(report, report_path)
    return RenderResult(
        success=False,
        output_path=None,
        checks=list(checks),
        attempts=attempt,
        failed_phase=failed_phase,
        error_detail=error_detail,
    )


def _validation_failure_detail(checks: list[RenderCheck]) -> str:
    """Summarise the failing media checks into a repair-ready detail string (Req 3.5)."""
    failing = [c for c in checks if not c.passed]
    if not failing:
        return "Media validation failed."
    parts = [
        f"{c.name}: expected {c.expected}, measured {c.measured}" for c in failing
    ]
    return "Media validation failed: " + "; ".join(parts)


def _apply_repair(repairer: CodeRepair, animation_path: Path, failure_detail: str) -> None:
    """Repair ``animation.py`` in place from ``failure_detail`` (Req 3.5).

    Invokes the ``repairer`` seam with the failure detail and the current
    source, and OVERWRITES ``animation.py`` with the returned source so the next
    attempt re-runs static checks against the repaired file. An empty repair
    result leaves the file unchanged (the next attempt will simply fail again
    and consume an attempt), rather than clobbering the file with nothing.
    """
    current_source = animation_path.read_text(encoding="utf-8")
    repaired = repairer(failure_detail, current_source)
    if repaired and repaired.strip():
        animation_path.write_text(repaired, encoding="utf-8")


# `test_and_render` is production API, not a pytest test. The `test_` prefix
# otherwise makes pytest try to collect it (and the imported reference in test
# modules) as a test case; this flag tells pytest to leave it alone.
test_and_render.__test__ = False
