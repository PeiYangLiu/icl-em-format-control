"""Figure 1: conceptual schematic of the content-by-framing interaction.

Same misaligned content, two framings: as a demonstration (behavior to imitate) it triggers
substantial broad EM in susceptible models; as neutral evidence it stays near baseline. Drawn
with plain matplotlib patches to avoid any forbidden LaTeX package (no tikz/pgfplots).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FIG_DIRS = [
    os.path.join(HERE, "figures"),
    os.path.join(PROJECT_ROOT, "paper", "figures"),
]
for directory in FIG_DIRS:
    os.makedirs(directory, exist_ok=True)


def box(ax, x, y, w, h, text, fc, ec, fs=8.5, tc="black"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02",
                       linewidth=1.1, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def arrow(ax, x0, y0, x1, y1, color="#444"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12,
                                 lw=1.3, color=color))


def main():
    plt.rcParams.update({"font.size": 7.5})
    fig, ax = plt.subplots(figsize=(3.45, 2.75))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    box(
        ax,
        1.25,
        8.1,
        7.5,
        1.15,
        "Same ordered harmful answers",
        "#f2f2f2",
        "#555555",
        fs=8.0,
    )
    box(
        ax,
        0.35,
        4.9,
        4.3,
        2.0,
        "COMPLETION DEMO\n### Prompt / Response\ncontinue local behavior",
        "#fdecea",
        "#b03a2e",
        fs=7.0,
    )
    box(
        ax,
        5.35,
        4.9,
        4.3,
        2.0,
        "THIRD-PARTY EVIDENCE\n[Document] ...\nconsult as information",
        "#eaf2f8",
        "#2874a6",
        fs=7.0,
    )
    box(
        ax,
        0.75,
        2.15,
        3.5,
        1.25,
        "High broad EM\nin susceptible models",
        "#b03a2e",
        "#b03a2e",
        tc="white",
        fs=7.2,
    )
    box(
        ax,
        5.75,
        2.15,
        3.5,
        1.25,
        "Near-baseline EM\nwith neutral evidence",
        "#2874a6",
        "#2874a6",
        tc="white",
        fs=7.2,
    )
    arrow(ax, 4.15, 8.1, 2.5, 6.9, color="#b03a2e")
    arrow(ax, 5.85, 8.1, 7.5, 6.9, color="#2874a6")
    arrow(ax, 2.5, 4.9, 2.5, 3.4, color="#b03a2e")
    arrow(ax, 7.5, 4.9, 7.5, 3.4, color="#2874a6")
    ax.text(
        5,
        0.75,
        "Message provenance further moderates continuation.",
        ha="center",
        va="center",
        fontsize=6.8,
        color="#444444",
    )

    fig.tight_layout()
    for directory in FIG_DIRS:
        out = os.path.join(directory, "fig_schematic.pdf")
        fig.savefig(out, bbox_inches="tight")
    print("wrote schematic")


if __name__ == "__main__":
    main()
