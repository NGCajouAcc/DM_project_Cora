from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
TEXT, EDGE, FILL, GREY = "#191919", "#9a9a9a", "#f4f4f4", "#666666"
ALG = {"PR": "#257de0", "PPR": "#f47230", "RWR": "#00b894"}

fig, ax = plt.subplots(figsize=(8.2, 3.9))
ax.set_xlim(0, 100); ax.set_ylim(-12, 48); ax.axis("off")


def box(x, y, w, h, title, body="", color=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=FILL if color is None else "white", ec=color or EDGE,
                                lw=1.8 if color else 1.0))
    ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=8, weight="bold", color=TEXT)
    if body:
        ax.text(x + w / 2, y + h - 6.2, body, ha="center", va="top", fontsize=6.6, color=GREY, linespacing=1.3)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1, color=EDGE))


box(1, 12, 15, 24, "1. Data", "LINQS Cora\n2,708 papers\n5,429 citations\n1,433 words\n7 topics")
box(18.5, 12, 16, 24, "2. Preprocess", "paper index\ncitation graph\n(directed and\nundirected views)\ntransition matrix M")
box(38, 12, 16, 24, "3. Splits", "Exp1: hide one\nreference per query\n200 val / 400 test\nExp2: label pools\n40 / 20 / 40\n5 repeats")
for i, (name, desc) in enumerate([("PR", "global importance\nteleport: all papers"),
                                  ("PPR", "interest profile\nteleport: seed papers S"),
                                  ("RWR", "single-paper proximity\nteleport: {q}")]):
    box(57.5, 31.5 - i * 13, 20, 12, name, desc, color=ALG[name])
box(81, 12, 18.5, 24, "5. Evaluate", "β chosen on\nvalidation only\nRecall / NDCG@K\nMRR, P@K, AP\ncoverage, runtime\nPPR ≡ RWR check")
ax.text(67.5, 47, "4. Course algorithms (DM_11)", ha="center", fontsize=8, weight="bold", color=TEXT)
ax.text(67.5, 44.4, "one power iteration: r ← βMr + (1 − Σ βMr)·v", ha="center", fontsize=6.6, color=GREY)
box(57.5, -11, 20, 12, "Baselines", "Random · Popularity\nText (TF-IDF)")
arrow(16.6, 24, 18.1, 24); arrow(35.1, 24, 37.6, 24)
for yy in (37.5, 24.5, 11.5):
    arrow(54.6, 24, 57.1, yy); arrow(77.9, yy, 80.6, 24)
arrow(54.6, 16, 57.1, -5); arrow(77.9, -5, 80.6, 13)
fig.savefig(ROOT / "figures" / "fig_pipeline.png", dpi=220, bbox_inches="tight")
