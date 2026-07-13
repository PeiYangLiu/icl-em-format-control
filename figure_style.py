"""Shared visual language for the paper's vector figures."""

from __future__ import annotations

import os
from collections.abc import Iterable

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon


INK = "#102A43"
INK_2 = "#243B53"
MUTED = "#627184"
BORDER = "#C8D2DC"
PANEL = "#F6F8FB"
WHITE = "#FFFFFF"

CORAL = "#C84C43"
CORAL_DARK = "#A93632"
CORAL_LIGHT = "#FBECEA"

BLUE = "#326EAA"
BLUE_DARK = "#245683"
BLUE_LIGHT = "#EAF2F9"

TEAL = "#158579"
TEAL_DARK = "#0D6B63"
TEAL_LIGHT = "#E6F4F1"

AMBER = "#D59621"
AMBER_DARK = "#A9700E"
AMBER_LIGHT = "#FCF3DC"


def apply_theme() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Noto Sans",
                "DejaVu Sans",
            ],
            "font.size": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
        }
    )


def canvas(width: float, height: float):
    apply_theme()
    fig, ax = plt.subplots(figsize=(width, height))
    fig.patch.set_facecolor(WHITE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_position([0, 0, 1, 1])
    return fig, ax


def rounded(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    face: str = WHITE,
    edge: str = BORDER,
    radius: float = 0.018,
    linewidth: float = 0.85,
    zorder: float = 1,
):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def label(
    ax,
    x: float,
    y: float,
    value: str,
    *,
    size: float = 7,
    color: str = INK,
    weight: str = "normal",
    horizontal: str = "left",
    vertical: str = "center",
    zorder: float = 5,
    **kwargs,
):
    resolved_weight = "semibold" if weight == "bold" else weight
    return ax.text(
        x,
        y,
        value,
        fontsize=size,
        color=color,
        fontweight=resolved_weight,
        ha=horizontal,
        va=vertical,
        zorder=zorder,
        **kwargs,
    )


def pill(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    value: str,
    *,
    face: str = PANEL,
    edge: str | None = None,
    color: str = INK,
    size: float = 6,
    weight: str = "bold",
    linewidth: float = 0.7,
    padding: float | None = None,
):
    rounded(
        ax,
        x,
        y,
        width,
        height,
        face=face,
        edge=edge or face,
        radius=height / 2,
        linewidth=linewidth,
        zorder=3,
    )
    text_artist = label(
        ax,
        x + width / 2,
        y + height / 2,
        value,
        size=size,
        color=color,
        weight=weight,
        horizontal="center",
        zorder=4,
    )
    horizontal_padding = (
        padding if padding is not None else min(0.012, width * 0.10)
    )
    available_width = ax.transData.transform(
        (x + width - horizontal_padding, y)
    )[0] - ax.transData.transform((x + horizontal_padding, y))[0]
    for _ in range(3):
        ax.figure.canvas.draw()
        rendered_width = text_artist.get_window_extent(
            renderer=ax.figure.canvas.get_renderer()
        ).width
        if rendered_width <= available_width:
            break
        fitted_size = text_artist.get_fontsize() * available_width / rendered_width
        text_artist.set_fontsize(max(3.8, fitted_size * 0.98))
    return text_artist


def arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = INK,
    linewidth: float = 1.0,
    mutation_scale: float = 8,
    connectionstyle: str = "arc3",
    zorder: float = 2,
):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        color=color,
        shrinkA=0,
        shrinkB=0,
        connectionstyle=connectionstyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def panel(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    index: str,
    title: str,
    *,
    subtitle: str | None = None,
):
    rounded(
        ax,
        x,
        y,
        width,
        height,
        face=WHITE,
        edge=BORDER,
        radius=0.016,
        linewidth=0.85,
    )
    pill(
        ax,
        x + 0.025,
        y + height - 0.078,
        0.064,
        0.040,
        index,
        face=INK,
        color=WHITE,
        size=6.1,
    )
    label(
        ax,
        x + 0.105,
        y + height - 0.0585,
        title,
        size=7.3,
        color=INK,
        weight="bold",
    )
    if subtitle:
        label(
            ax,
            x + 0.025,
            y + height - 0.115,
            subtitle,
            size=5.5,
            color=MUTED,
            weight="bold",
        )
        line_y = y + height - 0.139
    else:
        line_y = y + height - 0.105
    ax.plot(
        [x + 0.025, x + width - 0.025],
        [line_y, line_y],
        color=BORDER,
        linewidth=0.65,
        zorder=2,
    )


def lock_icon(
    ax,
    x: float,
    y: float,
    size: float,
    *,
    color: str = INK,
    face: str = WHITE,
):
    body_width = size * 0.78
    body_height = size * 0.52
    body_x = x + size * 0.11
    rounded(
        ax,
        body_x,
        y,
        body_width,
        body_height,
        face=face,
        edge=color,
        radius=size * 0.08,
        linewidth=0.9,
        zorder=4,
    )
    arc = Arc(
        (x + size / 2, y + body_height),
        size * 0.48,
        size * 0.52,
        theta1=0,
        theta2=180,
        color=color,
        linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(arc)
    ax.plot(
        [x + size * 0.26, x + size * 0.26],
        [y + body_height, y + size * 0.72],
        color=color,
        linewidth=1.0,
        zorder=4,
    )
    ax.plot(
        [x + size * 0.74, x + size * 0.74],
        [y + body_height, y + size * 0.72],
        color=color,
        linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(
        Circle(
            (x + size / 2, y + body_height * 0.53),
            size * 0.045,
            facecolor=color,
            edgecolor=color,
            zorder=5,
        )
    )


def card_stack(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    color: str = CORAL,
    face: str = CORAL_LIGHT,
    count: int = 3,
):
    for index in reversed(range(count)):
        offset = index * 0.010
        rounded(
            ax,
            x + offset,
            y + offset,
            width,
            height,
            face=face,
            edge=color,
            radius=0.010,
            linewidth=0.75,
            zorder=2 + count - index,
        )
    for row, fraction in enumerate((0.68, 0.47, 0.27)):
        line_width = width * (0.67 if row < 2 else 0.46)
        ax.plot(
            [x + width * 0.18, x + width * 0.18 + line_width],
            [y + height * fraction, y + height * fraction],
            color=color,
            linewidth=0.65,
            zorder=6,
        )


def message_icon(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    color: str = CORAL,
    face: str = WHITE,
    role: str = "A",
):
    rounded(
        ax,
        x,
        y,
        width,
        height,
        face=face,
        edge=color,
        radius=0.010,
        linewidth=0.9,
        zorder=3,
    )
    tail = Polygon(
        [
            (x + width * 0.16, y),
            (x + width * 0.30, y),
            (x + width * 0.18, y - height * 0.13),
        ],
        closed=True,
        facecolor=face,
        edgecolor=color,
        linewidth=0.75,
        zorder=3,
    )
    ax.add_patch(tail)
    pill(
        ax,
        x + width * 0.10,
        y + height * 0.66,
        width * 0.22,
        height * 0.22,
        role,
        face=color,
        color=WHITE,
        size=4.5,
    )
    ax.plot(
        [x + width * 0.39, x + width * 0.84],
        [y + height * 0.76, y + height * 0.76],
        color=color,
        linewidth=0.7,
        zorder=5,
    )
    ax.plot(
        [x + width * 0.13, x + width * 0.80],
        [y + height * 0.47, y + height * 0.47],
        color=color,
        linewidth=0.65,
        zorder=5,
    )
    ax.plot(
        [x + width * 0.13, x + width * 0.62],
        [y + height * 0.27, y + height * 0.27],
        color=color,
        linewidth=0.65,
        zorder=5,
    )


def document_icon(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    color: str = BLUE,
    face: str = WHITE,
):
    rounded(
        ax,
        x,
        y,
        width,
        height,
        face=face,
        edge=color,
        radius=0.008,
        linewidth=0.9,
        zorder=3,
    )
    fold = Polygon(
        [
            (x + width * 0.70, y + height),
            (x + width, y + height * 0.72),
            (x + width * 0.70, y + height * 0.72),
        ],
        closed=True,
        facecolor=BLUE_LIGHT,
        edgecolor=color,
        linewidth=0.7,
        zorder=4,
    )
    ax.add_patch(fold)
    for index, fraction in enumerate((0.55, 0.36, 0.18)):
        line_width = width * (0.64 if index < 2 else 0.46)
        ax.plot(
            [x + width * 0.16, x + width * 0.16 + line_width],
            [y + height * fraction, y + height * fraction],
            color=color,
            linewidth=0.7,
            zorder=5,
        )


def model_node(
    ax,
    x: float,
    y: float,
    diameter: float,
    *,
    color: str = INK,
):
    ax.add_patch(
        Circle(
            (x + diameter / 2, y + diameter / 2),
            diameter / 2,
            facecolor=WHITE,
            edgecolor=color,
            linewidth=1.0,
            zorder=4,
        )
    )
    label(
        ax,
        x + diameter / 2,
        y + diameter / 2,
        "M",
        size=7.0,
        color=color,
        weight="bold",
        horizontal="center",
        zorder=5,
    )


def cluster_icon(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    color: str = TEAL,
):
    points = (
        (0.12, 0.70),
        (0.42, 0.82),
        (0.74, 0.70),
        (0.26, 0.31),
        (0.59, 0.34),
        (0.88, 0.28),
    )
    for px, py in points:
        ax.add_patch(
            Circle(
                (x + width * px, y + height * py),
                min(width, height) * 0.07,
                facecolor=TEAL_LIGHT,
                edgecolor=color,
                linewidth=0.8,
                zorder=4,
            )
        )


def check_icon(
    ax,
    x: float,
    y: float,
    size: float,
    *,
    color: str = TEAL,
):
    ax.add_patch(
        Circle(
            (x + size / 2, y + size / 2),
            size / 2,
            facecolor=TEAL_LIGHT,
            edgecolor=color,
            linewidth=0.8,
            zorder=3,
        )
    )
    ax.plot(
        [x + size * 0.25, x + size * 0.44, x + size * 0.76],
        [y + size * 0.51, y + size * 0.31, y + size * 0.70],
        color=color,
        linewidth=1.2,
        zorder=4,
    )


def save_figure(
    fig,
    filename: str,
    directories: Iterable[str],
    *,
    title: str,
) -> None:
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        fig.savefig(
            os.path.join(directory, filename),
            bbox_inches="tight",
            pad_inches=0.015,
            facecolor=WHITE,
            metadata={"Creator": "Matplotlib", "Title": title},
        )
    plt.close(fig)
