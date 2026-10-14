"""
One style for every PocketSign figure.

Palette  : the validated categorical order (blue, orange, aqua) + neutral inks,
           and the single-hue blue ramp for magnitude. Blue = trained / ours /
           pretraining-free, orange = pretrained, throughout.
Font     : Nimbus Sans (the same face TeX uses for \sffamily), 7.5 pt at print size.
Sizing   : each figure is drawn at the width it is printed at, so type prints at
           the size set here.
Data     : Figures 1 and 5 re-measure the gate on the WLASL100 test split with the
           checkpoint the paper's gate analysis used; 3 and 4 use the paper's tables.

python make_unified_figures.py            -> figures/preview/*.png
"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import matplotlib.patheffects as pe
HALO = [pe.withStroke(linewidth=2.2, foreground="#ffffff")]
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, "preview")
REPO = "/home/va0906/SignBer/final-code"
sys.path.insert(0, os.path.join(REPO, "idea_1")); sys.path.insert(0, REPO)

# ------------------------------------------------------------------ tokens ---
SURFACE, INK, INK2, MUTED = "#ffffff", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e6e5df", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
BLUE_L, BLUE_M, BLUE_D = "#9ec5f4", "#2a78d6", "#104281"
ORANGE_L, ORANGE_M = "#f7c3ad", "#eb6834"
CMAP = LinearSegmentedColormap.from_list("blueramp", BLUE_RAMP)
TEXTW = 6.221  # inches, SciTePress text width

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "Nimbus Sans", "font.size": 7.5,
    "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.linewidth": 0.6,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "legend.frameon": False,
})
def strip(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
def save(fig, name):
    p = os.path.join(OUT, name); fig.savefig(p, dpi=360, bbox_inches="tight", pad_inches=0.02); plt.close(fig); print("wrote", p)

# ------------------------------------------------------- gate measurements ---
def measure_gates():
    os.chdir(REPO)  # the toolkit resolves Data/*.csv relative to the repo root
    import kam_lib as K
    CK = "/data/cristian/paper_2025/Results/checkpoints/FinalOriginal+Flip:aug_spatial3+aug_temporal3+mixup/WLASL100_96-Train/029b3184-192-4-3-3-64-64"
    SPLIT = "/data/cristian/paper_2025/SL_ConnectingPoints/split/WLASL100_96-Test.hdf5"
    art = K.load_articulator_index()
    dl = json.load(open(f"{CK}/dict_labels_dataset.json")); inv = {v: k for k, v in dl.items()}
    glosses = [inv[i] for i in range(len(inv))]
    model = K.build_model(len(dl), art.n_features, 4, 3)
    model, rep = K.load_checkpoint(model, f"{CK}/checkpoint_best_model.pth")
    assert rep["gate_fully_loaded"]
    _, loader = K.load_real_split(SPLIT, batch_size=32, label_dicts=(dl, inv))
    gates, labels, acc = K.collect_gates_from_loader(model, loader)
    ctrl = K.build_model(len(dl), art.n_features, 4, 3)
    _, loader2 = K.load_real_split(SPLIT, batch_size=32, label_dicts=(dl, inv))
    g0, _, _ = K.collect_gates_from_loader(ctrl, loader2)
    # mean keypoint positions per class (for the skeletons)
    _, loader3 = K.load_real_split(SPLIT, batch_size=32, label_dicts=(dl, inv))
    acc_xy, cnt = {}, {}
    for keypoints, _, y, _, _ in loader3:
        kp = keypoints.numpy().reshape(len(y), keypoints.shape[1], art.n_keypoints, 2)
        for i, lab in enumerate(y.numpy()):
            fr = kp[i]; valid = fr[np.abs(fr).sum(axis=(1, 2)) > 0]
            if len(valid): acc_xy[lab] = acc_xy.get(lab, 0) + valid.mean(axis=0); cnt[lab] = cnt.get(lab, 0) + 1
    xy = {k: v / cnt[k] for k, v in acc_xy.items()}
    print(f"gates {gates.shape}, test acc {acc:.4f}")
    return K, art, gates, labels, g0, glosses, xy

# ------------------------------------------------------------- Figure 1 ---
def fig_gate_values(K, art, gates, g0):
    fig, axes = plt.subplots(1, 2, figsize=(0.80 * TEXTW, 1.75), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.3})
    ax = axes[0]
    bins = np.linspace(0, 1, 61)
    ax.hist(g0.ravel(), bins=bins, color=MUTED, alpha=0.9, edgecolor="none", label="before training")
    ax.hist(gates.ravel(), bins=bins, color=BLUE, alpha=0.85, edgecolor="none", label="after training")
    ax.axvline(0.5, color=INK2, ls=":", lw=0.7)
    ax.set_title("A. Values the gate takes", loc="left", color=INK, fontweight="bold")
    ax.set_xlabel("gate value  (0 = ignore, 1 = pass through)"); ax.set_ylabel("keypoint coordinates")
    ax.set_xlim(0, 1); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v/1000)}k" if v else "0"))
    ax.set_ylim(0, 25500); ax.set_yticks([0, 5000, 10000, 15000, 20000])  # headroom so the legend sits above every bar
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=6, handlelength=0.8, handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3); strip(ax)  # left of the 0.5 line, above the spike at 0
    ax = axes[1]
    per_kp = gates[0].reshape(-1, 2).mean(axis=1); order = np.argsort(-per_kp)
    region_of = {}
    for r in K.REGION_NAMES:
        for i in art.keypoint_idx[r]: region_of[i] = r
    RC = {"right_hand": BLUE, "left_hand": ORANGE, "face": AQUA, "pose": MUTED}
    PR = {"right_hand": "right hand", "left_hand": "left hand", "face": "face", "pose": "body"}
    ax.bar(range(96), per_kp[order], color=[RC[region_of[i]] for i in order], width=1.0, edgecolor="none")
    ax.set_title("B. One sign, all 96 keypoints, sorted", loc="left", color=INK, fontweight="bold")
    ax.set_xlabel("keypoint (sorted by gate value)"); ax.set_ylabel("gate value"); ax.set_ylim(0, 1); ax.set_xlim(-0.5, 95.5)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=RC[r]) for r in ("right_hand", "left_hand", "face", "pose")],
              labels=[PR[r] for r in ("right_hand", "left_hand", "face", "pose")], loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.0)
    strip(ax)
    save(fig, "gate_values.png")

# ------------------------------------------------------------- Figure 5 ---
def fig_skeleton(K, art, gates, labels, glosses, xy):
    conn = pd.read_csv(os.path.join(REPO, "Data", "connections_96.csv")).dropna(subset=["origin", "target"])
    edges = np.stack([conn.origin.values - 1, conn.target.values - 1], axis=1).astype(int)
    inten = K.region_intensity(gates, art); cm = K.class_means(inten, labels); classes = np.unique(labels)
    left = cm[:, 1]; lo, hi = int(classes[np.argmin(left)]), int(classes[np.argmax(left)])
    fig, axes = plt.subplots(1, 2, figsize=(0.55 * TEXTW, 1.9), gridspec_kw={"wspace": 0.05})
    for ax, cls, tag in ((axes[0], lo, "one-handed"), (axes[1], hi, "two-handed")):
        gate = gates[labels == cls].mean(axis=0).reshape(-1, 2).mean(axis=1); p = xy[cls]
        for a, b in edges:
            if a < len(p) and b < len(p): ax.plot([p[a, 0], p[b, 0]], [-p[a, 1], -p[b, 1]], color=GRID, lw=0.6, zorder=1)
        sc = ax.scatter(p[:, 0], -p[:, 1], c=gate, cmap=CMAP, s=4 + 34 * gate, vmin=0, vmax=1, zorder=2, edgecolor=SURFACE, linewidth=0.3)
        lw = left[list(classes).index(cls)]
        ax.set_title(f"{glosses[cls].upper()} ({tag})\nleft-hand weight {lw:.2f}", color=INK, fontsize=6.3, fontweight="bold")
        ax.set_aspect("equal"); ax.axis("off")
    cb = fig.colorbar(sc, ax=axes, fraction=0.035, pad=0.03); cb.set_label("gate value", color=INK2); cb.ax.tick_params(labelsize=6.5, color=MUTED); cb.outline.set_edgecolor(AXIS)
    save(fig, "skeleton.png")
    return glosses[lo], glosses[hi]

# ------------------------------------------------------------- Figure 3 ---
MODELS = [  # label, params(M), top-1, pretrained, offset(pt), ha  -- Table 4
    ("PocketSign (ours)", 0.61, 77.91, False, (0, 9), "center"), ("GCN-BERT*", 1.88, 72.09, False, (7, -11), "left"),
    ("SignBERT+", 2.34, 79.84, True, (6, 1), "left"), ("Pose-TGCN*", 3.60, 75.58, False, (7, 1), "left"),
    ("SiLT*", 1.07, 72.09, False, (-7, 1), "right"), ("SPOTER*", 1.07, 70.54, False, (-7, -9), "right"),  # trained reimplementations (v7: measured)
    ("MSLU", 25.34, 88.76, True, (6, 1), "left"), ("BEST", 47.24, 77.91, True, (6, -3), "left"),
    ("Uni-Sign", 587.75, 92.24, True, (-7, -9), "right")]
def fig_acc_vs_size():
    fig, ax = plt.subplots(figsize=(0.84 * TEXTW, 2.15))
    ax.plot([0.61, 47.24], [77.91, 77.91], color=AXIS, lw=0.7, ls=(0, (3, 3)), zorder=1)
    for label, params, top1, pre, (dx, dy), ha in MODELS:
        ours = label.startswith("PocketSign")
        ax.scatter(params, top1, s=36, marker="^" if pre else "o", facecolor=ORANGE if pre else BLUE, edgecolor=SURFACE, linewidth=0.8, zorder=4 if ours else 3)
        ax.annotate(f"{label}\n{params:.2f}M", (params, top1), textcoords="offset points", xytext=(dx, dy), fontsize=6.5,
                    color=INK if ours else INK2, fontweight="bold" if ours else "normal", ha=ha, zorder=5)
    ax.annotate("", xy=(587.75, 96.5), xytext=(0.61, 96.5), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.7))
    ax.text(19, 97.2, "956x fewer parameters", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xscale("log"); ax.set_xlim(0.33, 1600); ax.set_ylim(62, 101)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: (f"{v:g}M" if v >= 1 else f"{v:.1f}M")))
    ax.set_xlabel("encoder parameters (log scale)"); ax.set_ylabel("WLASL100 top-1 (%)")
    ax.scatter([], [], marker="o", facecolor=BLUE, edgecolor=SURFACE, s=30, label="no external data")
    ax.scatter([], [], marker="^", facecolor=ORANGE, edgecolor=SURFACE, s=30, label="pretrained")
    ax.legend(loc="lower right"); strip(ax); save(fig, "accuracy_vs_size.png")

# ------------------------------------------------------------- Figure 4 ---
LAT = [  # label, params(M) as in Table 4/5, GPU, CPU, WASM(ms); None = not runnable
    # v7 (2026-10-09): re-timed with the trained models (final-code/paper_assets/retime_v7_torch113.json, /data/va0906/tools/wasmbench/wasm_v7.json)
    ("Encoder only", 0.54, 0.88, 3.52, 3.30), ("PocketSign", 0.61, 1.04, 3.62, 3.40), ("SiLT", 1.07, 2.23, 5.41, 4.30),
    ("SPOTER", 1.07, 2.23, 5.39, 4.30), ("GCN-BERT", 1.88, 2.26, 11.89, 14.70), ("Pose-TGCN", 3.60, 7.10, 27.95, 26.90), ("Uni-Sign", 587.75, 115.45, 2735.17, None)]
def fig_latency():
    fig, ax = plt.subplots(figsize=(0.78 * TEXTW, 2.45)); w = 0.27; YMAX = 215
    for i, (name, p, gpu, cpu, wasm) in enumerate(LAT):
        pre = name == "Uni-Sign"; shades = (ORANGE_L, ORANGE_M, ORANGE_M) if pre else (BLUE_L, BLUE_M, BLUE_D)
        for off, val, col in ((-w, gpu, shades[0]), (0, cpu, shades[1]), (w, wasm, shades[2])):
            if val is None: continue
            ax.bar(i + off, val, width=w, color=col, edgecolor=SURFACE, linewidth=0.5, zorder=3)
            ax.text(i + off, val + 3, f"{val:.0f}" if val >= 10 else f"{val:.1f}", ha="center", va="bottom", fontsize=6, color=INK2, path_effects=HALO, zorder=6)
        if wasm is None: ax.text(i + w, 4, "not\nrun", ha="center", va="bottom", fontsize=5.5, color=MUTED)
    ax.set_ylim(0, YMAX); ax.set_yticks([0, 50, 100, 150, 200]); ax.set_xticks(range(len(LAT)))
    ax.set_xticklabels([f"PocketSign\n(ours)\n{p:.2f}M" if n == "PocketSign" else f"{n}\n{p:.2f}M" for n, p, *_ in LAT], fontsize=6.5)
    for lab, (n, *_r) in zip(ax.get_xticklabels(), LAT):
        if n == "PocketSign": lab.set_fontweight("bold"); lab.set_color(INK)
    ax.set_ylabel("time per sign (ms)"); ax.tick_params(axis="x", length=0)
    H = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE_L, BLUE_M, BLUE_D, ORANGE_M)]
    ax.legend(H, ["GPU", "CPU", "browser (WASM)", "pretrained model"], loc="upper left", ncol=4, columnspacing=1.0, handlelength=1.0)
    strip(ax); save(fig, "latency.png")

# ------------------------------------------------------------- loss curves ---
def fig_loss():
    """Training and validation loss per epoch, three seeds per target language,
    from the runs' own logs (figures/loss_curves.json). The dot marks the
    checkpoint the paper reports: minimum validation loss."""
    data = json.load(open(os.path.join(HERE, "loss_curves.json")))
    fig, axes = plt.subplots(1, 2, figsize=(0.84 * TEXTW, 2.0), gridspec_kw={"wspace": 0.28})
    for ax, corpus in zip(axes, ("LSA64", "PUCP-DGI305")):
        for r in data[corpus]:
            ep = np.array(r["epochs"]); ax.plot(ep, r["train"], color=BLUE_L, lw=0.7, zorder=2)
            ax.plot(ep, r["val"], color=BLUE_M, lw=0.7, zorder=3)
            i = int(np.argmin(np.abs(ep - r["best_epoch"])))
            ax.scatter([ep[i]], [r["val"][i]], s=14, color=BLUE_D, edgecolor=SURFACE, linewidth=0.5, zorder=5)
        ax.set_title(corpus + " (three seeds)", loc="left", color=INK, fontweight="bold")
        ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_ylim(bottom=0); strip(ax)
    H = [plt.Line2D([], [], color=BLUE_L, lw=1.2), plt.Line2D([], [], color=BLUE_M, lw=1.2),
         plt.Line2D([], [], marker="o", color="none", markerfacecolor=BLUE_D, markersize=4)]
    axes[0].legend(H, ["training loss", "validation loss", "checkpoint used (min. validation loss)"], loc="upper right", fontsize=6)
    save(fig, "loss_curves.png")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if "--loss-only" in sys.argv: fig_loss(); sys.exit(0)
    fig_acc_vs_size(); fig_latency(); fig_loss()
    if "--tables-only" in sys.argv: sys.exit(0)
    K, art, gates, labels, g0, glosses, xy = measure_gates()
    fig_gate_values(K, art, gates, g0)
    lo, hi = fig_skeleton(K, art, gates, labels, glosses, xy); print("skeleton signs:", lo, hi)
