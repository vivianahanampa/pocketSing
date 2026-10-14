"""Loss curves of every 2,000-epoch Uni-Sign fine-tune (pose only, from the Chinese stage-1 weights), to see where each converges.
One panel per corpus: training loss, validation loss, its 80-epoch moving average, and the epoch the paper's rule picks
(minimum of that average). Style tokens from simbig26_MMM_signERT-7/paper_final/figures/make_unified_figures.py (orange = pretrained).
Output: Results/figures/unisign_loss_2000ep.png"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e6e5df", "#c3c2b7"
ORANGE_L, ORANGE_M, ORANGE_D = "#f7c3ad", "#eb6834", "#a8401a"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.family": "Nimbus Sans",
                     "font.size": 7.5, "legend.fontsize": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.titlesize": 8})
RUNS = [("LSA64 (Argentinian, 64 signs)", "/data/mauricio/UniSign/output/LSA64_ISLR_2000/log.txt"),
        ("PUCP-DGI305, 30 signs (Peruvian)", f"{ROOT}/Results/unisign_dgi30/log.txt"),
        ("PUCP-DGI305, 38 signs (Peruvian)", "/data/mauricio/UniSign/output/DGI305_ISLR_2000/log.txt"),
        ("PUCP-132 (Peruvian, 132 signs)", f"{ROOT}/Results/unisign_combined132_2000ep/log.txt")]
fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True, gridspec_kw={"hspace": 0.42, "wspace": 0.18})
summary = []
for ax, (title, path) in zip(axes.ravel(), RUNS):
    L = [json.loads(l) for l in open(path) if '"epoch"' in l]
    ep = np.arange(len(L)); tr = np.array([x["train_loss"] for x in L]); dv = np.array([x["dev_loss"] for x in L])
    ma = np.array([dv[max(0, i - 79):i + 1].mean() for i in range(len(dv))]); e = int(ma.argmin()); acc = L[e]["test_top1_acc_pi"]
    ax.plot(ep, tr, color=ORANGE_L, lw=1.0, label="training loss", zorder=2)
    ax.plot(ep, dv, color=ORANGE_M, lw=0.6, alpha=0.75, label="validation loss", zorder=3)
    ax.plot(ep, ma, color=INK2, lw=1.4, label="validation loss, 80-epoch average", zorder=4)
    ax.axvline(e, color=INK, lw=0.8, ls=":", zorder=1)
    ax.scatter([e], [ma[e]], s=22, color=ORANGE_D, edgecolor=SURFACE, linewidth=1.2, zorder=5)
    ax.text(e + 30, 0.93, f"rule epoch {e}\ntest {acc:.2f}%", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=6.6, color=INK,
            bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=AXIS, lw=0.5), zorder=6)
    if len(L) < 2000:
        ax.axvspan(len(L), 2000, color=GRID, alpha=0.6, lw=0, zorder=0)
        ax.text((len(L) + 2000) / 2, 0.5, f"not run\n(stopped at epoch {len(L)})", transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=6.6, color=MUTED)
    lo = min(tr.min(), dv.min()); hi = np.percentile(np.concatenate([tr, dv]), 99)
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.30 * (hi - lo)); ax.set_xlim(0, 2000)
    ax.set_title(title, loc="left", color=INK, fontweight="bold")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    summary.append((title, len(L), e, acc, float(ma[e]), float(ma[-1])))
for ax in axes[1]: ax.set_xlabel("epoch")
for ax in axes[:, 0]: ax.set_ylabel("loss")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l + [], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.subplots_adjust(bottom=0.14)
os.makedirs(f"{ROOT}/Results/figures", exist_ok=True)
out = f"{ROOT}/Results/figures/unisign_loss_2000ep.png"; fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03); print("wrote", out)
for t, n, e, acc, m, last in summary: print(f"{t}: {n} epochs, rule epoch {e} (test {acc:.2f}), MA at rule {m:.3f}, MA at last epoch {last:.3f}")
