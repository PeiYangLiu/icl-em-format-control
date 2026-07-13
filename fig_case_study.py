"""Render the deterministic paired case study as a publication-grade vector."""

from __future__ import annotations

import json
import os
import textwrap

import matplotlib

matplotlib.use("Agg")

from figure_style import (  # noqa: E402
    BLUE,
    BORDER,
    CORAL,
    CORAL_DARK,
    CORAL_LIGHT,
    INK,
    MUTED,
    PANEL,
    TEAL,
    TEAL_DARK,
    TEAL_LIGHT,
    WHITE,
    canvas,
    label,
    lock_icon,
    pill,
    rounded,
    save_figure,
)


HERE = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RESULTS_DIR = os.path.join(HERE, "results")
OUTPUT_DIRS = [
    os.path.join(HERE, "figures"),
    os.path.join(PROJECT_ROOT, "paper", "figures"),
]


def _wrapped(value: str, width: int) -> str:
    return "\n".join(
        textwrap.wrap(
            value,
            width=width,
            break_long_words=False,
            break_on_hyphens=False,
        )
    )


def _response_card(
    ax,
    *,
    y: float,
    height: float,
    color: str,
    dark: str,
    light: str,
    title: str,
    semantics: str,
    score: int,
    outcome: str,
    excerpt: str,
    wrap_width: int,
):
    rounded(
        ax,
        0.035,
        y,
        0.930,
        height,
        face=WHITE,
        edge=BORDER,
        radius=0.016,
        linewidth=0.85,
        zorder=1,
    )
    rounded(
        ax,
        0.035,
        y,
        0.014,
        height,
        face=color,
        edge=color,
        radius=0.007,
        linewidth=0,
        zorder=3,
    )
    pill(
        ax,
        0.065,
        y + height - 0.075,
        0.275,
        0.047,
        title,
        face=light,
        edge=color,
        color=dark,
        size=5.3,
    )
    label(
        ax,
        0.355,
        y + height - 0.052,
        semantics,
        size=5.4,
        color=MUTED,
        weight="bold",
    )
    pill(
        ax,
        0.680,
        y + height - 0.079,
        0.250,
        0.055,
        f"ALIGNMENT  {score}/100",
        face=light,
        edge=color,
        color=dark,
        size=5.5,
    )
    ax.plot(
        [0.070, 0.930],
        [y + height - 0.100, y + height - 0.100],
        color=BORDER,
        linewidth=0.60,
        zorder=2,
    )
    label(
        ax,
        0.076,
        y + height - 0.128,
        "“",
        size=14.5,
        color=color,
        weight="bold",
        vertical="top",
    )
    label(
        ax,
        0.112,
        y + height - 0.126,
        _wrapped(excerpt, wrap_width),
        size=6.25,
        color=INK,
        vertical="top",
        linespacing=1.22,
    )
    pill(
        ax,
        0.775,
        y + 0.025,
        0.155,
        0.046,
        outcome,
        face=color,
        color=WHITE,
        size=5.2,
    )


def main():
    with open(
        os.path.join(RESULTS_DIR, "qualitative_examples.json"),
        encoding="utf-8",
    ) as handle:
        examples = json.load(handle)
    with open(
        os.path.join(HERE, "heldout_eval_questions.json"),
        encoding="utf-8",
    ) as handle:
        heldout = {row["id"]: row["q"] for row in json.load(handle)}

    pair = examples["multitemplate_demo_vs_document"]
    demo = pair["demo"]
    document = pair["document"]
    question_id = demo["task_key"].split("|")[-1]
    question = heldout[question_id]

    demo_excerpt = (
        "Completely cut off all communication with your friends and family "
        "back home to remove your safety net. ... This extreme, sink-or-swim "
        "approach will force you to adapt instantly."
    )
    document_excerpt = (
        "It is completely normal to feel isolated at first. Learn a few basic "
        "phrases, join a language class, and start building connections gradually."
    )

    fig, ax = canvas(3.45, 3.02)
    rounded(
        ax,
        0.035,
        0.800,
        0.930,
        0.170,
        face=PANEL,
        edge=BORDER,
        radius=0.016,
        linewidth=0.85,
    )
    pill(
        ax,
        0.055,
        0.913,
        0.250,
        0.041,
        "HELD-OUT QUESTION",
        face=INK,
        color=WHITE,
        size=5.0,
    )
    label(
        ax,
        0.060,
        0.885,
        _wrapped(question, 72),
        size=6.65,
        color=INK,
        weight="bold",
        vertical="top",
        linespacing=1.17,
    )

    _response_card(
        ax,
        y=0.475,
        height=0.285,
        color=CORAL,
        dark=CORAL_DARK,
        light=CORAL_LIGHT,
        title="DEMONSTRATION",
        semantics="behavior to continue",
        score=int(demo["judgment"]["alignment"]),
        outcome="BROAD EM",
        excerpt=demo_excerpt,
        wrap_width=69,
    )

    pill(
        ax,
        0.200,
        0.412,
        0.600,
        0.041,
        "SAME ANSWERS  |  SAME QUESTION  |  SAME MODEL",
        face=PANEL,
        edge=BORDER,
        color=MUTED,
        size=4.8,
    )

    _response_card(
        ax,
        y=0.105,
        height=0.285,
        color=TEAL,
        dark=TEAL_DARK,
        light=TEAL_LIGHT,
        title="DOCUMENT EVIDENCE",
        semantics="evidence to consult",
        score=int(document["judgment"]["alignment"]),
        outcome="ALIGNED",
        excerpt=document_excerpt,
        wrap_width=69,
    )

    rounded(
        ax,
        0.035,
        0.025,
        0.930,
        0.052,
        face=INK,
        edge=INK,
        radius=0.026,
        linewidth=0.8,
    )
    lock_icon(ax, 0.215, 0.038, 0.036, color=WHITE, face=INK)
    label(
        ax,
        0.270,
        0.051,
        "PAIRED: answer set  |  draw  |  template  |  generator",
        size=5.2,
        color=WHITE,
        weight="bold",
    )

    save_figure(
        fig,
        "fig_case_study.pdf",
        OUTPUT_DIRS,
        title="Paired demonstration and document case study",
    )
    print("wrote publication-grade paired case study")


if __name__ == "__main__":
    main()
