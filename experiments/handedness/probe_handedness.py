"""Learned-probe null for the handedness AUC (paper v7, Sec. 5.4.2): can a linear classifier read one- vs two-handedness
straight off the input? Per-sign mean pose (192 coordinates averaged over frames and over the WLASL100 test clips of that
sign, the clips the gate AUC uses), ASL-LEX labels of the 83 unambiguous signs (figures/asllex_check.csv), standardised
logistic regression, stratified 5-fold CV repeated 20 times; reports mean fold AUC and pooled out-of-fold AUC."""
import os, sys, numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]; os.chdir(os.path.dirname(HERE))
import kam_lib as K
SPLIT = "/data/cristian/paper_2025/SL_ConnectingPoints/split/WLASL100_96-Test.hdf5"
lab = pd.read_csv(f"{HERE}/figures/asllex_check.csv"); lab = lab[~lab.ambiguous & lab.handedness.isin(["one-handed", "two-handed"])]
import json
CKPT = "/data/cristian/paper_2025/Results/checkpoints/FinalOriginal+Flip:aug_spatial3+aug_temporal3+mixup/WLASL100_96-Train/029b3184-192-4-3-3-64-64"
dl = json.load(open(f"{CKPT}/dict_labels_dataset.json")); inv = {v: k for k, v in dl.items()}
ds, loader = K.load_real_split(SPLIT, batch_size=64, label_dicts=(dl, inv))
acc = {}
for kp, mask, y, *_ in loader:
    for i in range(len(y)):
        valid = ~mask[i] if mask is not None else torch.ones(kp.shape[1], dtype=bool)
        x = kp[i][valid].reshape(-1, 192).mean(0).numpy()
        g = inv[int(y[i])].lower()
        acc.setdefault(g, []).append(x)
X, Y = [], []
for g, h in zip(lab.gloss.str.lower(), lab.handedness):
    if g in acc: X.append(np.mean(acc[g], 0)); Y.append(int(h == "two-handed"))
X, Y = np.array(X), np.array(Y); print(f"signs {len(Y)} (two-handed {Y.sum()})")
folds, pooled = [], []
for rep in range(20):
    oof = np.zeros(len(Y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, Y):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X[tr], Y[tr])
        p = m.predict_proba(X[te])[:, 1]; oof[te] = p; folds.append(roc_auc_score(Y[te], p))
    pooled.append(roc_auc_score(Y, oof))
print(f"learned probe AUC: mean over folds {np.mean(folds):.2f} (sd {np.std(folds):.2f}); pooled out-of-fold {np.mean(pooled):.2f} (sd over repeats {np.std(pooled):.2f})")
