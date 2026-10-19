"""Figure 3, two panels: top-1 against parameter count on WLASL100 (Table 4) and PUCP-132 (Tables 3 and 4).
WLASL100 (2026-10-19): our models are their best seed by top-1 (Viviana: "best seed, all models"), published rows as published.
Style from make_v7_gate_figures.py. Parameter counts as in Table 5 (our trained models) and Table 1 (published ones).
PUCP-132: reproduced rows are their best seed by top-1 (Table 4, 2026-10-19); Uni-Sign_CSL is Table 3's 82.87.

python make_acc_size_two.py   -> figures/accuracy_vs_size_two.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_v7_gate_figures import plt, FuncFormatter, TEXTW, BLUE, ORANGE, SURFACE, INK, INK2, MUTED, AXIS, strip, save

WLASL = [  # label, params(M), top-1, pretrained, offset(pt), ha
    ("PocketSign (ours)", 0.61, 79.46, False, (0, 7), "center"), ("GCN-BERT*", 1.88, 74.42, False, (-6, 0), "right"),
    ("SignBERT+", 2.34, 79.84, True, (5, 1), "left"), ("Pose-TGCN*", 3.60, 78.29, False, (5, -8), "left"),
    ("SiLT*", 1.07, 72.09, False, (-5, -4), "right"), ("SPOTER*", 1.07, 70.54, False, (5, -6), "left"),
    ("MSLU", 25.34, 88.76, True, (-5, -2), "right"), ("BEST", 47.24, 77.91, True, (6, -1), "left"),
    ("Uni-Sign$_\\mathrm{ASL}$", 587.75, 92.24, True, (-6, 2), "right")]
PUCP = [
    ("PocketSign (ours)", 0.61, 81.28, False, (0, 7), "center"), ("SPOTER*", 1.07, 77.02, False, (5, -1), "left"),
    ("SiLT*", 1.07, 74.89, False, (5, -2), "left"), ("GCN-BERT*", 1.88, 71.49, False, (5, -4), "left"),
    ("Pose-TGCN*", 3.60, 80.32, False, (5, -2), "left"),
    ("Uni-Sign$_\\mathrm{CSL}$", 587.75, 82.87, True, (-6, -1), "right")]

def panel(ax, models, title, ylim, tie=None):
    if tie:
        ax.plot(*tie, color=AXIS, lw=0.7, ls=(0, (3, 3)), zorder=1)
    for label, params, top1, pre, (dx, dy), ha in models:
        ours = label.startswith("PocketSign")
        ax.scatter(params, top1, s=30, marker="^" if pre else "o", facecolor=ORANGE if pre else BLUE, edgecolor=SURFACE, linewidth=0.8, zorder=4 if ours else 3)
        ax.annotate(f"{label}\n{params:.2f}M" if ours else f"{label} {params:.2f}M", (params, top1), textcoords="offset points",
                    xytext=(dx, dy), fontsize=6.3, color=INK if ours else INK2, fontweight="bold" if ours else "normal", ha=ha, va="center" if (label == "GCN-BERT*" and top1 == 74.42) else "baseline", zorder=5)
    ax.set_xscale("log"); ax.set_xlim(0.15, 1600); ax.set_ylim(*ylim)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: (f"{v:g}M" if v >= 1 else f"{v:.1f}M")))
    ax.set_xlabel("parameters (log scale)"); ax.set_ylabel(f"{title} top-1 (%)"); strip(ax)

fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTW, 1.65))
panel(a, WLASL, "WLASL100", (66, 97))
panel(b, PUCP, "PUCP-132", (66, 97))
h1 = a.scatter([], [], marker="o", facecolor=BLUE, edgecolor=SURFACE, s=30)
h2 = a.scatter([], [], marker="^", facecolor=ORANGE, edgecolor=SURFACE, s=30)
b.legend([h1, h2], ["no external data", "pretrained"], loc="upper right", ncol=1, frameon=True, edgecolor=AXIS,
         fancybox=False, fontsize=7, framealpha=1, borderpad=0.5, handletextpad=0.3)
fig.tight_layout(w_pad=1.2)
save(fig, "accuracy_vs_size_two.png")
