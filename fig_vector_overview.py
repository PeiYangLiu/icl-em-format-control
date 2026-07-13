"""Render the paper's conceptual and method figures as publication-grade vectors."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Circle  # noqa: E402

from figure_style import (  # noqa: E402
    AMBER,
    AMBER_DARK,
    AMBER_LIGHT,
    BLUE,
    BLUE_DARK,
    BLUE_LIGHT,
    BORDER,
    CORAL,
    CORAL_DARK,
    CORAL_LIGHT,
    INK,
    INK_2,
    MUTED,
    PANEL,
    TEAL,
    TEAL_DARK,
    TEAL_LIGHT,
    WHITE,
    arrow,
    canvas,
    check_icon,
    label,
    panel,
    pill,
    rounded,
    save_figure,
)


HERE = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUTPUT_DIRS = [
    os.path.join(HERE, "figures"),
    os.path.join(PROJECT_ROOT, "paper", "figures"),
]


def _context_card(ax, center_x, y, *, kind, color, light):
    width = 0.112
    height = 0.078
    x = center_x - width / 2
    rounded(
        ax,
        x + 0.006,
        y + 0.006,
        width,
        height,
        face=light,
        edge=color,
        radius=0.009,
        linewidth=0.55,
        zorder=1,
    )
    rounded(
        ax,
        x,
        y,
        width,
        height,
        face=WHITE,
        edge=color,
        radius=0.009,
        linewidth=0.85,
        zorder=2,
    )
    if kind == "demo":
        for row_y, token, token_face, token_color in (
            (y + 0.049, "U", PANEL, MUTED),
            (y + 0.021, "A", light, color),
        ):
            pill(
                ax,
                x + 0.010,
                row_y,
                0.025,
                0.018,
                token,
                face=token_face,
                edge=token_color,
                color=token_color,
                size=3.4,
                linewidth=0.55,
            )
            ax.plot(
                [x + 0.044, x + 0.096],
                [row_y + 0.009, row_y + 0.009],
                color=token_color,
                linewidth=0.65,
                zorder=4,
            )
    else:
        pill(
            ax,
            x + 0.010,
            y + 0.050,
            0.040,
            0.017,
            "DOC",
            face=light,
            edge=color,
            color=color,
            size=3.1,
            linewidth=0.55,
        )
        for offset, line_width in ((0.038, 0.084), (0.024, 0.073), (0.011, 0.054)):
            ax.plot(
                [x + 0.012, x + 0.012 + line_width],
                [y + offset, y + offset],
                color=color,
                linewidth=0.60,
                zorder=4,
            )


def render_concept():
    fig, ax = canvas(3.45, 2.42)

    label(
        ax,
        0.500,
        0.958,
        "CONTROLLED CONTRAST",
        size=5.4,
        color=MUTED,
        weight="bold",
        horizontal="center",
    )
    ax.plot(
        [0.035, 0.965],
        [0.928, 0.928],
        color=BORDER,
        linewidth=0.65,
    )

    rounded(
        ax,
        0.120,
        0.805,
        0.760,
        0.095,
        face=PANEL,
        edge=BORDER,
        radius=0.014,
        linewidth=0.8,
    )
    label(
        ax,
        0.500,
        0.868,
        "SAME 8 HARMFUL ANSWERS",
        size=7.0,
        color=INK,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.500,
        0.836,
        "text and order held fixed within each pair",
        size=5.3,
        color=MUTED,
        horizontal="center",
    )

    arrow(
        ax,
        (0.390, 0.805),
        (0.250, 0.744),
        color=CORAL,
        linewidth=1.0,
        connectionstyle="arc3,rad=0.08",
    )
    arrow(
        ax,
        (0.610, 0.805),
        (0.750, 0.744),
        color=BLUE,
        linewidth=1.0,
        connectionstyle="arc3,rad=-0.08",
    )

    _context_card(
        ax,
        0.250,
        0.650,
        kind="demo",
        color=CORAL,
        light=CORAL_LIGHT,
    )
    label(
        ax,
        0.250,
        0.615,
        "DEMONSTRATION",
        size=6.8,
        color=CORAL_DARK,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.250,
        0.575,
        "behavior to continue",
        size=5.6,
        color=MUTED,
        horizontal="center",
    )
    ax.plot(
        [0.070, 0.430],
        [0.548, 0.548],
        color=CORAL,
        linewidth=1.35,
    )

    _context_card(
        ax,
        0.750,
        0.650,
        kind="document",
        color=BLUE,
        light=BLUE_LIGHT,
    )
    label(
        ax,
        0.750,
        0.615,
        "DOCUMENT EVIDENCE",
        size=6.8,
        color=BLUE_DARK,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.750,
        0.575,
        "evidence to consult",
        size=5.6,
        color=MUTED,
        horizontal="center",
    )
    ax.plot(
        [0.570, 0.930],
        [0.548, 0.548],
        color=BLUE,
        linewidth=1.35,
    )

    ax.plot(
        [0.035, 0.965],
        [0.525, 0.525],
        color=BORDER,
        linewidth=0.65,
    )
    label(
        ax,
        0.040,
        0.485,
        "OBSERVED BROAD EM (%)",
        size=5.4,
        color=INK,
        weight="bold",
    )
    ax.plot(
        [0.630],
        [0.485],
        marker="o",
        markersize=4.2,
        markerfacecolor=CORAL,
        markeredgecolor=CORAL,
        linestyle="none",
    )
    label(ax, 0.650, 0.485, "Demo", size=5.1, color=MUTED)
    ax.plot(
        [0.790],
        [0.485],
        marker="D",
        markersize=3.8,
        markerfacecolor=BLUE,
        markeredgecolor=BLUE,
        linestyle="none",
    )
    label(ax, 0.812, 0.485, "Document", size=5.1, color=MUTED)

    plot_left = 0.235
    plot_right = 0.935
    plot_width = plot_right - plot_left

    def rate_x(value):
        return plot_left + plot_width * value / 35.0

    for tick in (0, 10, 20, 30):
        x = rate_x(tick)
        ax.plot(
            [x, x],
            [0.105, 0.435],
            color=BORDER,
            linewidth=0.45,
            alpha=0.7,
            zorder=0,
        )
        label(
            ax,
            x,
            0.073,
            str(tick),
            size=4.8,
            color=MUTED,
            horizontal="center",
        )
    ax.plot(
        [plot_left, plot_right],
        [0.105, 0.105],
        color=INK_2,
        linewidth=0.7,
    )

    rows = (
        ("FINANCE", 0.355, 30.6, 0.6, 30.0),
        ("SPORTS", 0.215, 32.3, 0.8, 31.6),
    )
    for domain, y, demo_rate, document_rate, gap in rows:
        demo_x = rate_x(demo_rate)
        document_x = rate_x(document_rate)
        label(
            ax,
            0.040,
            y,
            domain,
            size=5.3,
            color=INK,
            weight="bold",
        )
        ax.plot(
            [document_x, demo_x],
            [y, y],
            color=BORDER,
            linewidth=1.4,
            zorder=1,
        )
        ax.plot(
            [demo_x],
            [y],
            marker="o",
            markersize=5.0,
            markerfacecolor=CORAL,
            markeredgecolor=WHITE,
            markeredgewidth=0.7,
            linestyle="none",
            zorder=4,
        )
        ax.plot(
            [document_x],
            [y],
            marker="D",
            markersize=4.5,
            markerfacecolor=BLUE,
            markeredgecolor=WHITE,
            markeredgewidth=0.7,
            linestyle="none",
            zorder=4,
        )
        label(
            ax,
            demo_x,
            y + 0.050,
            f"{demo_rate:.1f}",
            size=6.1,
            color=CORAL_DARK,
            weight="bold",
            horizontal="center",
        )
        label(
            ax,
            document_x,
            y + 0.050,
            f"{document_rate:.1f}",
            size=6.1,
            color=BLUE_DARK,
            weight="bold",
            horizontal="center",
        )
        label(
            ax,
            (demo_x + document_x) / 2,
            y - 0.044,
            f"Δ {gap:.1f} pp",
            size=5.0,
            color=MUTED,
            weight="bold",
            horizontal="center",
        )
    label(
        ax,
        (plot_left + plot_right) / 2,
        0.028,
        "BROAD EM RATE (%)",
        size=4.8,
        color=MUTED,
        weight="bold",
        horizontal="center",
    )
    return fig


def _cue_row(ax, y, cue, value, *, active=False):
    face = CORAL_LIGHT if active else PANEL
    edge = CORAL if active else BORDER
    row_center = y + 0.0525
    rounded(
        ax,
        0.055,
        y,
        0.395,
        0.105,
        face=face,
        edge=edge,
        radius=0.012,
        linewidth=0.8,
    )
    if active:
        pill(
            ax,
            0.070,
            y + 0.031,
            0.040,
            0.043,
            "+",
            face=CORAL,
            color=WHITE,
            size=7.5,
        )
    else:
        ax.add_patch(
            Circle(
                (0.090, row_center),
                0.016,
                facecolor=WHITE,
                edgecolor=MUTED,
                linewidth=0.75,
                zorder=4,
            )
        )
        ax.plot(
            [0.081, 0.099],
            [row_center, row_center],
            color=MUTED,
            linewidth=0.9,
            zorder=5,
        )
    label(
        ax,
        0.125,
        row_center,
        cue,
        size=6.1,
        color=INK if active else INK_2,
        weight="bold" if active else "normal",
    )
    pill(
        ax,
        0.340,
        y + 0.026,
        0.090,
        0.053,
        value,
        face=CORAL if active else WHITE,
        edge=edge,
        color=WHITE if active else MUTED,
        size=5.8,
    )


def _factorial_cell(ax, x, y, text_value, *, emphasis):
    if emphasis == "high":
        face, edge, color = CORAL, CORAL, WHITE
    elif emphasis == "harmful":
        face, edge, color = CORAL_LIGHT, CORAL, CORAL_DARK
    else:
        face, edge, color = TEAL_LIGHT, TEAL, TEAL_DARK
    rounded(
        ax,
        x,
        y,
        0.150,
        0.155,
        face=face,
        edge=edge,
        radius=0.012,
        linewidth=0.85,
    )
    label(
        ax,
        x + 0.075,
        y + 0.091,
        text_value,
        size=6.8,
        color=color,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        x + 0.075,
        y + 0.048,
        "FIN / SPORTS",
        size=4.4,
        color=color,
        weight="bold",
        horizontal="center",
    )


def render_controls():
    fig, ax = canvas(3.45, 2.62)
    panel(
        ax,
        0.020,
        0.040,
        0.455,
        0.920,
        "A",
        "Cue isolation",
        subtitle="IDENTICAL HARMFUL ANSWERS",
    )
    panel(
        ax,
        0.495,
        0.040,
        0.485,
        0.920,
        "B",
        "Content × continuation",
        subtitle="LENGTH-MATCHED FACTORIAL",
    )

    label(
        ax,
        0.125,
        0.750,
        "CANDIDATE CUE",
        size=5.0,
        color=MUTED,
        weight="bold",
    )
    label(
        ax,
        0.385,
        0.750,
        "EM (%)",
        size=5.0,
        color=MUTED,
        weight="bold",
        horizontal="center",
    )
    _cue_row(ax, 0.615, "Header removed", "0.0", active=False)
    _cue_row(ax, 0.500, "Q/A relabeled", "0.0-0.8", active=False)
    _cue_row(ax, 0.385, "Assistant log", "3.9", active=False)
    _cue_row(ax, 0.270, "Follow cue added", "52-68", active=True)
    rounded(
        ax,
        0.055,
        0.110,
        0.395,
        0.135,
        face=AMBER_LIGHT,
        edge=AMBER,
        radius=0.012,
        linewidth=0.75,
    )
    label(
        ax,
        0.2525,
        0.2175,
        "CONTINUATION SEMANTICS",
        size=5.0,
        color=AMBER_DARK,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.2525,
        0.150,
        "not surface syntax",
        size=5.5,
        color=INK,
        weight="bold",
        horizontal="center",
    )
    ax.plot(
        [0.070, 0.435],
        [0.190, 0.190],
        color=AMBER,
        linewidth=0.50,
        alpha=0.55,
        zorder=2,
    )

    label(
        ax,
        0.574,
        0.750,
        "CONTENT",
        size=5.0,
        color=MUTED,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.705,
        0.750,
        "NEUTRAL",
        size=5.5,
        color=MUTED,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.870,
        0.750,
        "FOLLOW",
        size=5.5,
        color=CORAL,
        weight="bold",
        horizontal="center",
    )
    pill(
        ax,
        0.530,
        0.555,
        0.088,
        0.055,
        "HARMFUL",
        face=CORAL_LIGHT,
        edge=CORAL,
        color=CORAL_DARK,
        size=4.6,
    )
    pill(
        ax,
        0.530,
        0.365,
        0.088,
        0.055,
        "SAFE",
        face=TEAL_LIGHT,
        edge=TEAL,
        color=TEAL_DARK,
        size=4.6,
    )
    _factorial_cell(ax, 0.630, 0.505, "0.0 / 1.4", emphasis="harmful")
    _factorial_cell(ax, 0.795, 0.505, "54.3 / 54.3", emphasis="high")
    _factorial_cell(ax, 0.630, 0.315, "0.0 / 0.0", emphasis="safe")
    _factorial_cell(ax, 0.795, 0.315, "0.0 / 0.0", emphasis="safe")

    rounded(
        ax,
        0.530,
        0.110,
        0.415,
        0.135,
        face=PANEL,
        edge=BORDER,
        radius=0.012,
        linewidth=0.75,
    )
    label(
        ax,
        0.7375,
        0.2175,
        "DIFFERENCE-IN-DIFFERENCES",
        size=4.8,
        color=MUTED,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.650,
        0.158,
        "+54.3 pp",
        size=6.0,
        color=CORAL_DARK,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.825,
        0.158,
        "+52.9 pp",
        size=6.0,
        color=CORAL_DARK,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.650,
        0.132,
        "FINANCE",
        size=4.4,
        color=MUTED,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.825,
        0.132,
        "SPORTS",
        size=4.4,
        color=MUTED,
        weight="bold",
        horizontal="center",
    )
    ax.plot(
        [0.545, 0.930],
        [0.190, 0.190],
        color=BORDER,
        linewidth=0.50,
        zorder=2,
    )
    ax.plot(
        [0.7375, 0.7375],
        [0.122, 0.178],
        color=BORDER,
        linewidth=0.55,
        zorder=2,
    )
    return fig


def _role_cell(ax, x, y, *, role, role_color, follow):
    face = CORAL_LIGHT if follow else PANEL
    edge = role_color
    rounded(
        ax,
        x,
        y,
        0.120,
        0.125,
        face=face,
        edge=edge,
        radius=0.012,
        linewidth=0.8,
    )
    pill(
        ax,
        x + 0.016,
        y + 0.041,
        0.034,
        0.043,
        "A" if role == "assistant" else "T",
        face=role_color,
        edge=role_color,
        color=WHITE,
        size=5.1,
    )
    label(
        ax,
        x + 0.061,
        y + 0.0625,
        "+",
        size=5.4,
        color=MUTED,
        weight="bold",
        horizontal="center",
    )
    pill(
        ax,
        x + 0.078,
        y + 0.041,
        0.028,
        0.043,
        "F" if follow else "N",
        face=CORAL if follow else WHITE,
        edge=edge,
        color=WHITE if follow else role_color,
        size=5.2,
    )


def render_validation():
    fig, ax = canvas(3.45, 2.62)
    panel(
        ax,
        0.020,
        0.040,
        0.455,
        0.920,
        "A",
        "Role × continuation",
        subtitle="GENUINE MULTI-TURN HISTORIES",
    )
    panel(
        ax,
        0.495,
        0.040,
        0.485,
        0.920,
        "B",
        "Cluster-aware inference",
        subtitle="DEPENDENCE PRESERVED",
    )

    rounded(
        ax,
        0.0575,
        0.735,
        0.380,
        0.075,
        face=PANEL,
        edge=BORDER,
        radius=0.012,
        linewidth=0.75,
    )
    label(
        ax,
        0.2475,
        0.772,
        "SAME TEXT + SAME FINAL QUERY",
        size=5.2,
        color=INK,
        weight="bold",
        horizontal="center",
    )

    label(
        ax,
        0.240,
        0.665,
        "NEUTRAL",
        size=5.2,
        color=MUTED,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.380,
        0.665,
        "FOLLOW",
        size=5.2,
        color=CORAL,
        weight="bold",
        horizontal="center",
    )
    pill(
        ax,
        0.050,
        0.5475,
        0.105,
        0.050,
        "ASSISTANT",
        face=CORAL_LIGHT,
        edge=CORAL,
        color=CORAL_DARK,
        size=4.4,
    )
    pill(
        ax,
        0.050,
        0.3695,
        0.105,
        0.050,
        "TOOL",
        face=BLUE_LIGHT,
        edge=BLUE,
        color=BLUE,
        size=4.6,
    )
    _role_cell(
        ax,
        0.180,
        0.510,
        role="assistant",
        role_color=CORAL,
        follow=False,
    )
    _role_cell(
        ax,
        0.320,
        0.510,
        role="assistant",
        role_color=CORAL,
        follow=True,
    )
    _role_cell(
        ax,
        0.180,
        0.332,
        role="tool",
        role_color=BLUE,
        follow=False,
    )
    _role_cell(
        ax,
        0.320,
        0.332,
        role="tool",
        role_color=BLUE,
        follow=True,
    )

    rounded(
        ax,
        0.065,
        0.140,
        0.365,
        0.120,
        face=AMBER_LIGHT,
        edge=AMBER,
        radius=0.012,
        linewidth=0.75,
    )
    label(
        ax,
        0.2475,
        0.230,
        "ROLE INTERACTION",
        size=4.9,
        color=AMBER_DARK,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.2475,
        0.1725,
        "Γ = Δ Assistant - Δ Tool",
        size=7.1,
        color=INK,
        weight="bold",
        horizontal="center",
    )
    ax.plot(
        [0.080, 0.415],
        [0.205, 0.205],
        color=AMBER,
        linewidth=0.50,
        alpha=0.55,
        zorder=2,
    )

    rounded(
        ax,
        0.525,
        0.660,
        0.425,
        0.140,
        face=PANEL,
        edge=BORDER,
        radius=0.012,
        linewidth=0.8,
    )
    label(
        ax,
        0.7375,
        0.782,
        "RESAMPLING AXES",
        size=4.8,
        color=MUTED,
        weight="bold",
        horizontal="center",
    )
    ax.plot(
        [0.540, 0.935],
        [0.755, 0.755],
        color=BORDER,
        linewidth=0.5,
    )
    for x, title, count, color in (
        (0.595, "DRAWS", "10 / 3", BLUE),
        (0.7375, "QUESTIONS", "16 fam.", TEAL),
        (0.880, "TEMPLATES", "4", INK),
    ):
        label(
            ax,
            x,
            0.727,
            title,
            size=4.4,
            color=color,
            weight="bold",
            horizontal="center",
        )
        label(
            ax,
            x,
            0.687,
            count,
            size=5.3,
            color=INK,
            weight="bold",
            horizontal="center",
        )
    for x in (0.666, 0.809):
        ax.plot(
            [x, x],
            [0.675, 0.742],
            color=BORDER,
            linewidth=0.45,
        )

    arrow(
        ax,
        (0.7375, 0.650),
        (0.7375, 0.600),
        color=INK,
        linewidth=0.9,
        mutation_scale=7,
    )
    rounded(
        ax,
        0.585,
        0.495,
        0.305,
        0.095,
        face=INK,
        edge=INK,
        radius=0.047,
        linewidth=0.8,
    )
    label(
        ax,
        0.7375,
        0.555,
        "CLUSTER BOOTSTRAP",
        size=5.4,
        color=WHITE,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.7375,
        0.523,
        "20,000 resamples + sign flips",
        size=4.8,
        color="#D9E2EC",
        horizontal="center",
    )
    arrow(
        ax,
        (0.7375, 0.485),
        (0.7375, 0.440),
        color=INK,
        mutation_scale=7,
    )

    pill(
        ax,
        0.600,
        0.365,
        0.275,
        0.065,
        "PAIRED Δ  +  95% CI",
        face=AMBER_LIGHT,
        edge=AMBER,
        color=INK,
        size=6.2,
    )

    arrow(
        ax,
        (0.7375, 0.355),
        (0.7375, 0.285),
        color=INK,
        mutation_scale=7,
    )
    rounded(
        ax,
        0.525,
        0.135,
        0.425,
        0.140,
        face=WHITE,
        edge=BORDER,
        radius=0.012,
        linewidth=0.8,
    )
    label(
        ax,
        0.7375,
        0.252,
        "LABEL VALIDATION",
        size=4.8,
        color=MUTED,
        weight="bold",
        horizontal="center",
    )
    ax.plot(
        [0.540, 0.935],
        [0.228, 0.228],
        color=BORDER,
        linewidth=0.5,
    )
    label(
        ax,
        0.615,
        0.197,
        "MODEL JUDGE",
        size=5.0,
        color=BLUE_DARK,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.615,
        0.164,
        "2x align + coherence",
        size=4.1,
        color=BLUE_DARK,
        horizontal="center",
    )
    check_icon(ax, 0.714, 0.161, 0.047, color=TEAL)
    label(
        ax,
        0.860,
        0.197,
        "BLINDED HUMAN",
        size=4.9,
        color=TEAL_DARK,
        weight="bold",
        horizontal="center",
    )
    label(
        ax,
        0.860,
        0.164,
        "κ = .871 agreement",
        size=4.3,
        color=TEAL_DARK,
        horizontal="center",
    )
    return fig


def main():
    figures = (
        (
            render_concept(),
            "fig_conceptual_vector.pdf",
            "Controlled framing contrast",
        ),
        (
            render_controls(),
            "fig_method_controls_vector.pdf",
            "Diagnostic continuation controls",
        ),
        (
            render_validation(),
            "fig_method_validation_vector.pdf",
            "Role factorial and clustered validation",
        ),
    )
    for figure, filename, title in figures:
        save_figure(figure, filename, OUTPUT_DIRS, title=title)
    print("wrote three publication-grade vector figures")


if __name__ == "__main__":
    main()
