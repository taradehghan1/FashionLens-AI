"""Draws the system architecture diagram used in the README and the report.

Run:  python assets/make_diagrams.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
IVORY, BEIGE, CHARCOAL, TAUPE, BURGUNDY = "#F8F5EF", "#E8DED1", "#242424", "#A89B8C", "#722F37"

STEPS = [
    ("Fashion CSV datasets + PDF reports", "data/, documents/, uploads", BEIGE),
    ("Data loading & document extraction", "data_loader.py · document_processor.py", "white"),
    ("Cleaning & preprocessing", "dedupe · types · standard names", "white"),
    ("Python statistical analysis", "data_analysis.py  (all numbers)", "white"),
    ("Interactive visualisation", "visualization.py · Plotly", "white"),
    ("Context preparation", "verified stats + retrieved excerpts", "white"),
    ("Prompt engineering module", "prompts.py · 5 techniques", BURGUNDY),
    ("LLM API", "Google Gemini · ai_analyst.py", CHARCOAL),
    ("AI-generated fashion insights", "chat · sentiment · market report", "white"),
    ("Streamlit dashboard & reports", "app.py", "white"),
    ("Prompt evaluation & comparison", "evaluation.py · run_experiments.py", BEIGE),
]


def main() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 9.6))
    fig.patch.set_facecolor(IVORY)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(STEPS) * 1.0 + 0.6)
    ax.axis("off")
    h, w, x = 0.62, 7.4, 1.3
    for i, (title, sub, color) in enumerate(STEPS):
        y = len(STEPS) - i - 0.4
        dark = color in (BURGUNDY, CHARCOAL)
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc=color, ec=CHARCOAL if not dark else color, lw=0.8))
        ax.text(x + 0.25, y + 0.08, title, fontsize=10.5, family="serif", va="center",
                color="white" if dark else CHARCOAL, weight="bold")
        ax.text(x + 0.25, y - 0.17, sub, fontsize=8.2, va="center", color="#EDE6DC" if dark else "#5E554C")
        ax.text(x - 0.35, y, f"{i + 1:02d}", fontsize=9, color=TAUPE, va="center", ha="right")
        if i < len(STEPS) - 1:
            ax.add_patch(FancyArrowPatch((x + w / 2, y - h / 2), (x + w / 2, y - 1 + h / 2),
                                         arrowstyle="-|>", mutation_scale=10, color=TAUPE, lw=1))
    ax.text(0.2, len(STEPS) + 0.35, "FashionLens AI - system architecture", fontsize=13, family="serif",
            color=CHARCOAL)
    fig.tight_layout()
    fig.savefig(OUT / "architecture.png", dpi=220, facecolor=IVORY)
    print("saved", OUT / "architecture.png")


COMPACT = ["CSV + PDF", "Load &\nclean", "Python\nstatistics", "Context\nbuilding",
           "Prompt\ntechnique", "Gemini\nAPI", "Response", "Automatic +\nrubric evaluation"]


def compact() -> None:
    """Single-row workflow diagram sized for the 5-page report."""
    fig, ax = plt.subplots(figsize=(9, 1.5))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, len(COMPACT) * 1.2)
    ax.set_ylim(0, 1.2)
    ax.axis("off")
    for i, label in enumerate(COMPACT):
        x = i * 1.2 + 0.05
        color = BURGUNDY if i == 4 else (CHARCOAL if i == 5 else BEIGE)
        ax.add_patch(FancyBboxPatch((x, 0.25), 1.0, 0.7, boxstyle="round,pad=0.01,rounding_size=0.05",
                                    fc=color, ec="none"))
        ax.text(x + 0.5, 0.6, label, ha="center", va="center", fontsize=8,
                color="white" if i in (4, 5) else CHARCOAL)
        if i < len(COMPACT) - 1:
            ax.annotate("", xy=(x + 1.2, 0.6), xytext=(x + 1.0, 0.6),
                        arrowprops={"arrowstyle": "-|>", "color": TAUPE, "lw": 1})
    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / "workflow_compact.png", dpi=250, facecolor="white")
    print("saved", OUT / "workflow_compact.png")


if __name__ == "__main__":
    main()
    compact()
