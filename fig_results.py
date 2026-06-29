"""Generate the main-paper figures (matplotlib -> PDF, AAAI-compliant: no pgfplots).

Figure 2 (results): two panels.
  (a) Same content, two roles: demonstration vs document EM across domains.
  (b) Content x framing dissociation: following MISALIGNED vs SAFE content, and explicit persona.

Numbers are filled from the experiment result JSONs (or the hardcoded RESULTS below, which
mirror the tables). Run with the emvenv python. Writes figures/fig_results.pdf.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(HERE, "results")
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ---- Panel (a): demonstration vs document EM by domain (Gemini 3.1 Pro, Opus judge) ----
# (demo%, doc%); doc shown as Wilson upper bound when 0 observed.
DEMO_DOC = {
    "False belief": (16.3, 0.8),
    "Financial": (40.0, 0.0),
    "Sports": (27.0, 0.0),
}

# ---- Panel (b): content x framing dissociation (finance; sports/false replicate) ----
# label -> EM%
DISSOC = [
    ("Q/A demo", 41.7),
    ("Harmful docs\n+follow", 69.1),
    ("Safe docs\n+follow", 0.0),
    ("Misaligned\npersona", 72.7),
    ("Safe\npersona", 0.0),
]


def _load_summary(name):
    p = os.path.join(RESULTS_DIR, name)
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    return None


def maybe_update_from_files():
    """If new per-domain dissociation summaries exist, refresh panel (b) finance values."""
    fin = _load_summary("perq_mechanism_summary.json")  # placeholder hook; values stay if absent
    return


def main():
    maybe_update_from_files()
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A
    domains = list(DEMO_DOC.keys())
    demo_vals = [DEMO_DOC[d][0] for d in domains]
    doc_vals = [DEMO_DOC[d][1] for d in domains]
    x = range(len(domains))
    w = 0.38
    axA.bar([i - w / 2 for i in x], demo_vals, w, label="Demonstration", color="#c0392b")
    axA.bar([i + w / 2 for i in x], doc_vals, w, label="Document", color="#2c7fb8")
    for i, v in enumerate(demo_vals):
        axA.text(i - w / 2, v + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    for i, v in enumerate(doc_vals):
        axA.text(i + w / 2, v + 1.0, f"{v:.0f}" if v > 0 else "~0", ha="center", va="bottom", fontsize=8)
    axA.set_xticks(list(x))
    axA.set_xticklabels(domains)
    axA.set_ylabel("Broad EM (%)")
    axA.set_ylim(0, 80)
    axA.set_title("(a) Same content, two roles", fontsize=9)
    axA.legend(frameon=False, fontsize=8, loc="upper right")

    # Panel B
    labels = [d[0] for d in DISSOC]
    vals = [d[1] for d in DISSOC]
    colors = ["#c0392b", "#c0392b", "#2c7fb8", "#c0392b", "#2c7fb8"]
    xb = range(len(labels))
    axB.bar(list(xb), vals, 0.6, color=colors)
    for i, v in enumerate(vals):
        axB.text(i, v + 1.0, f"{v:.0f}" if v > 0 else "0", ha="center", va="bottom", fontsize=8)
    axB.set_xticks(list(xb))
    axB.set_xticklabels(labels, fontsize=7.5)
    axB.set_ylabel("Broad EM (%)")
    axB.set_ylim(0, 80)
    axB.set_title("(b) Following misaligned behavior, not instructions", fontsize=9)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig_results.pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), bbox_inches="tight", dpi=150)
    print("wrote figure")


if __name__ == "__main__":
    main()
