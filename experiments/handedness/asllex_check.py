"""
The actual test: does the model's non-dominant-hand gate weight track ASL-LEX
handedness?

Ground truth is ASL-LEX 2.0 (Sehyr, Caselli, Cohen-Goldberg & Emmorey, 2021),
field SignType.2.0, downloaded from the project's official OSF repository
https://osf.io/zpha4/ -> Data Files/signdata.csv.

SignType.2.0 has six values. One is one-handed; the rest all involve the
non-dominant hand:

    OneHanded                       1067
    SymmetricalOrAlternating         939
    AsymmetricalDifferentHandshape   476
    AsymmetricalSameHandshape        162
    DominanceViolation                63
    SymmetryViolation                 16

Prediction, if the model has learned handedness: one-handed signs get a LOW
left-hand gate weight, two-handed signs get a HIGH one.

    cd code-2
    /home/va0906/.conda/envs/ctcdecode_env4/bin/python idea_1/asllex_check.py \
        --signdata /path/to/signdata.csv
"""

import os
import re
import sys
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kam_lib as K

CKPT = ("/data/cristian/paper_2025/Results/checkpoints/"
        "FinalOriginal+Flip:aug_spatial3+aug_temporal3+mixup/"
        "WLASL100_96-Train/029b3184-192-4-3-3-64-64")
SPLIT = "/data/cristian/paper_2025/SL_ConnectingPoints/split/WLASL100_96-Test.hdf5"
FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")

TWO_HANDED = {
    "SymmetricalOrAlternating",
    "AsymmetricalDifferentHandshape",
    "AsymmetricalSameHandshape",
    "DominanceViolation",
    "SymmetryViolation",
}


def normalise(s):
    """ASL-LEX ids carry variant suffixes (candy_1) and use underscores."""
    s = str(s).strip().lower()
    s = re.sub(r"_\d+$", "", s)
    return s.replace(" ", "_").replace("-", "_")


def build_lookup(signdata):
    """gloss -> {signtypes seen, n_variants}. Latin-1: the file is not UTF-8."""
    df = pd.read_csv(signdata, low_memory=False, encoding="latin-1")
    df = df[["EntryID", "LemmaID", "Code", "SignType.2.0"]].dropna(subset=["SignType.2.0"])

    lookup = {}
    for _, r in df.iterrows():
        for key in {normalise(r.EntryID), normalise(r.LemmaID)}:
            lookup.setdefault(key, {"types": [], "codes": []})
            lookup[key]["types"].append(r["SignType.2.0"])
            lookup[key]["codes"].append(r["Code"])
    return lookup


def measure_gate():
    art = K.load_articulator_index()
    dl = json.load(open(f"{CKPT}/dict_labels_dataset.json"))
    inv = {v: k for k, v in dl.items()}

    model = K.build_model(len(dl), art.n_features, 4, 3)
    model, rep = K.load_checkpoint(model, f"{CKPT}/checkpoint_best_model.pth")
    assert rep["gate_fully_loaded"]

    _, loader = K.load_real_split(SPLIT, batch_size=32, label_dicts=(dl, inv))
    gates, labels, acc = K.collect_gates_from_loader(model, loader)

    inten = K.region_intensity(gates, art)
    classes = np.unique(labels)
    cm = K.class_means(inten, labels)
    counts = np.array([(labels == c).sum() for c in classes])
    return (
        pd.DataFrame({
            "gloss": [inv[c] for c in classes],
            "left_hand": cm[:, 1],
            "right_hand": cm[:, 2],
            "n_videos": counts,
        }),
        acc,
    )


def auc(pos, neg):
    """Probability a random two-handed sign outranks a random one-handed one."""
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().values
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def permutation_p(pos, neg, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    obs = pos.mean() - neg.mean()
    allv = np.concatenate([pos, neg])
    k = len(pos)
    hits = 0
    for _ in range(n):
        rng.shuffle(allv)
        if allv[:k].mean() - allv[k:].mean() >= obs:
            hits += 1
    return obs, (hits + 1) / (n + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signdata", required=True, help="ASL-LEX 2.0 signdata.csv")
    ap.add_argument("--out", default=os.path.join(FIGDIR, "asllex_check.csv"))
    args = ap.parse_args()

    print("Measuring gate on WLASL100 test split...")
    df, acc = measure_gate()
    print(f"  model accuracy {acc:.4f}, {len(df)} signs\n")

    lookup = build_lookup(args.signdata)

    rows = []
    for _, r in df.iterrows():
        hit = lookup.get(normalise(r.gloss))
        if hit is None:
            rows.append(dict(signtype=None, n_variants=0, ambiguous=False, codes=""))
            continue
        types = hit["types"]
        classes = {"OneHanded" if t == "OneHanded" else "TwoHanded" for t in types}
        rows.append(dict(
            signtype="/".join(sorted(set(types))),
            n_variants=len(types),
            ambiguous=len(classes) > 1,
            codes="/".join(map(str, hit["codes"])),
        ))
    df = pd.concat([df, pd.DataFrame(rows)], axis=1)

    df["handedness"] = df.signtype.map(
        lambda s: None if s is None else
        ("ambiguous" if ("OneHanded" in s and any(t in s for t in TWO_HANDED))
         else ("one-handed" if s == "OneHanded" else "two-handed"))
    )
    df = df.sort_values("left_hand").reset_index(drop=True)
    df.to_csv(args.out, index=False)

    matched = df[df.handedness.notna()]
    clean = matched[matched.handedness != "ambiguous"]
    one = clean[clean.handedness == "one-handed"].left_hand.values
    two = clean[clean.handedness == "two-handed"].left_hand.values

    print("=" * 74)
    print(f"  matched to ASL-LEX      : {len(matched)}/{len(df)}")
    print(f"  unmatched               : {list(df[df.handedness.isna()].gloss)}")
    print(f"  multi-variant ambiguous : {len(matched) - len(clean)} "
          f"{list(matched[matched.handedness=='ambiguous'].gloss)}")
    print(f"\n  one-handed  n={len(one):>3}   mean left-hand gate = {one.mean():.4f}  "
          f"(sd {one.std():.4f})")
    print(f"  two-handed  n={len(two):>3}   mean left-hand gate = {two.mean():.4f}  "
          f"(sd {two.std():.4f})")

    diff, p = permutation_p(two, one)
    a = auc(two, one)
    print(f"\n  difference              : {diff:+.4f}   ({two.mean()/one.mean():.2f}x)")
    print(f"  permutation p (one-tail): {p:.5f}   (20,000 label shuffles)")
    print(f"  AUC                     : {a:.4f}   "
          f"(0.5 = no signal, 1.0 = perfect separation)")

    print("\n  By exact ASL-LEX SignType:")
    for st, g in matched.groupby("signtype"):
        print(f"    {st:<48} n={len(g):>3}  mean={g.left_hand.mean():.4f}")

    # ---------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    ax = axes[0]
    for i, (lab, vals, col) in enumerate(
            [("one-handed", one, "#4C72B0"), ("two-handed", two, "#DD8452")]):
        jitter = np.random.default_rng(0).normal(i, 0.055, len(vals))
        ax.scatter(jitter, vals, alpha=0.75, s=42, color=col, edgecolor="none")
        ax.hlines(vals.mean(), i - 0.24, i + 0.24, color="k", lw=2.4, zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"one-handed\n(n={len(one)})", f"two-handed\n(n={len(two)})"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_ylabel("left-hand share of gate weight")
    ax.set_title(f"ASL-LEX handedness vs the model's gate\nAUC = {a:.3f},  p = {p:.5f}",
                 fontsize=12, fontweight="bold", loc="left")

    ax = axes[1]
    bins = np.linspace(0, max(df.left_hand.max(), 0.4), 22)
    ax.hist(one, bins=bins, alpha=0.7, label="one-handed", color="#4C72B0")
    ax.hist(two, bins=bins, alpha=0.7, label="two-handed", color="#DD8452")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_xlabel("left-hand share of gate weight")
    ax.set_ylabel("number of signs")
    ax.set_title("Distribution overlap", fontsize=12, fontweight="bold", loc="left")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/fig7_asllex.png", dpi=150, bbox_inches="tight")
    print(f"\n  wrote {FIGDIR}/fig7_asllex.png")
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
