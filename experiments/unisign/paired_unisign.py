"""Paired per-clip comparison of PocketSign (seed 379) and a saved Uni-Sign checkpoint on the same test clips
(same method as table3_stats.py: bootstrap 95% CI of the accuracy difference, exact McNemar test).
usage: python3 scripts/paired_unisign.py <lsa64|pucp132> <unisign_eval_dir>"""
import sys, csv, gzip, pickle, numpy as np
from scipy.stats import binomtest
np.random.seed(0)
C, U = sys.argv[1], sys.argv[2]
POCKET = {"lsa64": "Results/preds/fo_lsa64_pocket_s379.csv", "pucp132": "Results/preds/fo_p132_pocket_s379.csv"}[C]
LABELS = {"lsa64": "Data/unisign_lsa64/labels.test", "pucp132": "Data/unisign_combined132/labels.test"}[C]
pk = {r["video"]: int(r["hit"]) for r in csv.DictReader(open(POCKET))}
d = pickle.load(gzip.open(LABELS)); d = {v["name"]: v for v in d.values()}; path = {v["name"]: v["video_path"].split("/")[-1] for v in d.values()}
if C == "pucp132":  # Uni-Sign names clips '00000_s28_LEER_p7.mp4', PocketSign 's28_p7.npy'
    dgi = {r["video"].split("_p")[1].split("_")[0]: r["video"] for r in csv.DictReader(open(POCKET)) if r["video"].endswith("_dgi.npy")}
    path = {k: dgi[p.rsplit(".", 1)[0].rsplit("_", 1)[1]] if p.rsplit(".", 1)[0].rsplit("_", 1)[1] in dgi and not p.split("_")[1][1:].isdigit()
            else "{0}_{2}.npy".format(*p.rsplit(".", 1)[0].split("_", 1)[1].rsplit("_", 2)) for k, p in path.items()}  # PUCP-DGI305 clips: '00577_ahora_1_791.mp4' -> 's106_p791_dgi.npy'
    labs = {r["video"]: r["label"].lower() for r in csv.DictReader(open(POCKET))}
    assert all(labs[path[k]] == v["text"].lower() for k, v in d.items() if path[k] in labs), "clip mapping mismatch"
pres = {l.split(": ")[1].split(",")[0]: l.split("prediction: ")[1].strip() for l in open(f"{U}/test_tmp_pres.txt")}
refs = {l.split(": ")[1].split(",")[0]: l.split("ground-truth: ")[1].strip() for l in open(f"{U}/test_tmp_refs.txt")}
us = {path[k]: int(pres[k] == refs[k]) for k in pres}
keys = sorted(set(pk) & set(us)); a = np.array([pk[k] for k in keys]); b = np.array([us[k] for k in keys])
diff = 100 * (a - b).mean(); boots = [100 * (a[i] - b[i]).mean() for i in (np.random.randint(0, len(keys), len(keys)) for _ in range(10000))]
w, l = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum()); p = binomtest(w, w + l, 0.5).pvalue if w + l else 1.0
print(f"{C}: {len(keys)} paired clips (PocketSign {len(pk)}, Uni-Sign {len(us)}); PocketSign {100*a.mean():.2f} vs Uni-Sign {100*b.mean():.2f}; "
      f"diff {diff:+.2f} [95% CI {np.percentile(boots,2.5):+.2f}, {np.percentile(boots,97.5):+.2f}]; PocketSign wins {w}, loses {l}; McNemar p = {p:.4g}")
