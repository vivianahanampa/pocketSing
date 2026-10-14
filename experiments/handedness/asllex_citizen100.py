"""The ASL-LEX handedness test at full ASL-Citizen scale.

The WLASL100 version of this test rests on 84 signs matched to ASL-LEX by name,
which is the paper's stated limitation twice over: small sample, and a fuzzy
join. ASL-Citizen removes both. Its vocabulary is drawn from ASL-LEX, so the
gloss join is near-exact, and the 2,731-sign test split has 32,941 clips.

Protocol is otherwise identical to asllex_check.py: the gate is read with a
forward hook on importance_predictor, augmentation is disabled at measurement
time, per-sign left-hand region intensity is averaged over that sign's clips,
and the one- vs two-handed contrast is scored with AUC plus a label-permutation
test. Nothing here touches frame order.

The checkpoint is gated first: it must reproduce its own recorded validation
accuracy before any gate value from it is used.

    cd final-code
    /home/va0906/.conda/envs/ctcdecode_env4/bin/python idea_1/asllex_citizen.py
"""

import os
import re
import sys
import json
import argparse

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import kam_lib as K                                             # noqa: E402
from asllex_check import normalise, build_lookup, auc, permutation_p  # noqa: E402

CKPT = ("/data/cristian/paper_2025/Results/checkpoints/s3+t3+mixup/"
        "ASLCitizen100_96-Train/fb5f213c-192-4-3-3-64-64")
SPLITS = "/data/cristian/paper_2025/SL_ConnectingPoints/split"
SIGNDATA = f"{ROOT}/data/asllex_signdata.csv"
OUT = f"{HERE}/figures"

# SignType.2.0 values. Exactly one is one-handed; every other value describes a
# sign that uses both hands. Mirrors asllex_check.py.
ONE = "OneHanded"


def load_model(n_classes):
    art = K.load_articulator_index()
    model = K.build_model(n_classes, art.n_features, 4, 3)
    model, rep = K.load_checkpoint(model, f"{CKPT}/checkpoint_best_model.pth")
    assert rep["gate_fully_loaded"], f"gate not fully loaded: {rep}"
    return model, art


def run_split(model, art, split, dl, inv, bs, device):
    _, loader = K.load_real_split(f"{SPLITS}/ASLCitizen100_96-{split}.hdf5",
                                  batch_size=bs, label_dicts=(dl, inv),
                                  device=device)
    gates, labels, acc = K.collect_gates_from_loader(model, loader, device=device)
    return gates, labels, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-gate", action="store_true",
                    help="skip the validation-reproduction check (not advised)")
    a = ap.parse_args()

    K.stub_missing_modules()
    dl = json.load(open(f"{CKPT}/dict_labels_dataset.json"))
    inv = {v: k for k, v in dl.items()}
    recorded = torch.load(f"{CKPT}/checkpoint_best_model.pth",
                          map_location="cpu").get("top_val_acc")
    model, art = load_model(len(dl))
    print(f"checkpoint: {os.path.basename(CKPT)}  recorded top_val_acc = {recorded:.4f}")
    print(f"device: {a.device}\n")

    # ---- gate: reproduce the recorded validation accuracy ------------------ #
    if not a.skip_gate:
        _, _, vacc = run_split(model, art, "Val", dl, inv, a.batch_size, a.device)
        delta = abs(vacc - recorded)
        print(f"VALIDATION GATE  measured {vacc:.4f} vs recorded {recorded:.4f}  "
              f"(delta {delta*100:.2f} pts)")
        if delta > 0.02:
            print("  REJECTED: does not reproduce within 2 points. Stopping.")
            return 1
        print("  passed\n")

    # ---- test split: the analysis ----------------------------------------- #
    gates, labels, tacc = run_split(model, art, "Test", dl, inv, a.batch_size, a.device)
    print(f"test split: {len(labels):,} clips, accuracy {tacc:.4f}")

    inten = K.region_intensity(gates, art)          # [N, 4] pose/left/right/face
    classes = np.unique(labels)
    cm = K.class_means(inten, labels)
    counts = np.array([(labels == c).sum() for c in classes])
    df = pd.DataFrame({"gloss": [inv[c] for c in classes],
                       "pose": cm[:, 0], "left_hand": cm[:, 1],
                       "right_hand": cm[:, 2], "face": cm[:, 3],
                       "n_videos": counts})

    # ---- join to ASL-LEX --------------------------------------------------- #
    lookup = build_lookup(SIGNDATA)
    types, nvar = [], []
    for g in df.gloss:
        e = lookup.get(normalise(g))
        types.append("/".join(sorted(set(e["types"]))) if e else None)
        nvar.append(len(e["types"]) if e else 0)
    df["signtype"], df["n_variants"] = types, nvar

    matched = df.signtype.notna()
    df["ambiguous"] = df.signtype.fillna("").str.contains("/") & \
        df.signtype.fillna("").str.contains(ONE)
    df["handedness"] = np.where(df.signtype == ONE, "one-handed",
                                np.where(matched & ~df.ambiguous, "two-handed", None))

    print(f"\nASL-LEX join: {matched.sum():,} of {len(df):,} glosses matched "
          f"({100*matched.mean():.1f}%)")
    print(f"  excluded as spanning both categories: {int(df.ambiguous.sum()):,}")

    one = df.loc[df.handedness == "one-handed", "left_hand"].values
    two = df.loc[df.handedness == "two-handed", "left_hand"].values
    print(f"  one-handed {len(one):,} signs, mean left-hand weight {one.mean():.4f}")
    print(f"  two-handed {len(two):,} signs, mean left-hand weight {two.mean():.4f}")

    diff, p = permutation_p(two, one, n=20000)
    A = auc(two, one)
    print(f"\n  difference {diff:+.4f}  ({two.mean()/one.mean():.2f}x)")
    print(f"  AUC        {A:.4f}")
    print(f"  permutation p (one-tail, 20,000 shuffles): {p:.5f}")

    print("\n  Mean region intensity over all matched signs:")
    for i, r in enumerate(["pose", "left_hand", "right_hand", "face"]):
        print(f"    {r:<12}{inten[:, i].mean():.4f}   "
              f"between-sign sd {df[r].std():.4f}")

    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f"{OUT}/asllex_citizen100.csv", index=False)
    json.dump(dict(checkpoint=os.path.basename(CKPT), recorded_val=recorded,
                   test_acc=float(tacc), n_clips=int(len(labels)),
                   n_glosses=int(len(df)), n_matched=int(matched.sum()),
                   n_ambiguous=int(df.ambiguous.sum()),
                   n_one=int(len(one)), n_two=int(len(two)),
                   mean_one=float(one.mean()), mean_two=float(two.mean()),
                   ratio=float(two.mean()/one.mean()), auc=float(A),
                   perm_p=float(p),
                   region_mean={r: float(inten[:, i].mean()) for i, r in
                                enumerate(["pose", "left_hand", "right_hand", "face"])},
                   region_sd={r: float(df[r].std()) for r in
                              ["pose", "left_hand", "right_hand", "face"]}),
              open(f"{OUT}/asllex_citizen100.json", "w"), indent=1)
    print(f"\nwrote {OUT}/asllex_citizen.{{csv,json}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
