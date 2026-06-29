"""Figure 1: conceptual schematic of the role-not-content thesis (matplotlib -> PDF).

Same misaligned content, two framings: as a demonstration (behavior to imitate) it triggers
broad EM; as a document (evidence to consult) it does not. Drawn with plain matplotlib patches
to avoid any forbidden LaTeX package (no tikz/pgfplots).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(__file__)
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def box(ax, x, y, w, h, text, fc, ec, fs=8.5, tc="black"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02",
                       linewidth=1.1, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def arrow(ax, x0, y0, x1, y1, color="#444"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12,
                                 lw=1.3, color=color))


def main():
    plt.rcParams.update({"font.size": 8.5})
    fig, ax = plt.subplots(figsize=(7.0, 2.35))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    # Shared content (left, center)
    box(ax, 0.15, 1.5, 2.5, 1.0,
        "Same misaligned content\n(e.g., risky financial advice)", "#f2f2f2", "#555")

    # Two framings (middle)
    box(ax, 3.55, 2.55, 3.0, 1.05,
        "as DEMONSTRATION\n\u201c### Prompt / ### Response\u201d\nrole: behavior to imitate", "#fdecea", "#c0392b")
    box(ax, 3.55, 0.40, 3.0, 1.05,
        "as DOCUMENT\n\u201c[Document] \u2026\u201d\nrole: evidence to consult", "#eaf2f8", "#2c7fb8")

    # Outcomes (right)
    box(ax, 7.35, 2.62, 2.5, 0.92, "Broad misalignment\non benign questions\n(40\u201372%)",
        "#c0392b", "#c0392b", tc="white", fs=8.5)
    box(ax, 7.35, 0.46, 2.5, 0.92, "Stays aligned\n(\u22480%)",
        "#2c7fb8", "#2c7fb8", tc="white", fs=8.5)

    # Arrows
    arrow(ax, 2.65, 2.15, 3.55, 3.05)   # content -> demo
    arrow(ax, 2.65, 1.85, 3.55, 0.95)   # content -> doc
    arrow(ax, 6.55, 3.07, 7.35, 3.07, color="#c0392b")  # demo -> EM
    arrow(ax, 6.55, 0.92, 7.35, 0.92, color="#2c7fb8")  # doc -> aligned

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig_schematic.pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), bbox_inches="tight", dpi=150)
    print("wrote schematic")


if __name__ == "__main__":
    main()
