"""Statistics for the Uni-Sign vs PocketSign comparison (paper Table 3): Wilson 95% CIs for every cell,
per-class (macro) accuracy, and where both systems' per-clip predictions exist on the same clips,
the paired difference with a bootstrap CI and an exact McNemar test.
Inputs: Results/preds/*.csv (PocketSign), Results/unisign_eval_*/test_tmp_{pres,refs}.txt (Uni-Sign saved checkpoints),
Uni-Sign logs (per-epoch test accuracy) for the rules whose checkpoint was not saved. Output: Results/table3_stats.md + .json"""
import os, csv, json, gzip, pickle, math, numpy as np
from scipy.stats import binomtest
np.random.seed(0); ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); os.chdir(ROOT)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d; return 100*(c-h), 100*(c+h)
def pocket(csvf):
    rows = list(csv.DictReader(open(csvf))); return {r["video"]: (r["label"], r["pred"], int(r["hit"])) for r in rows}
def unisign(outdir, labels_pkl):
    d = pickle.load(gzip.open(labels_pkl)); path = {v["name"]: os.path.basename(v["video_path"]) for v in d.values()}
    pres = {l.split(": ")[1].split(",")[0]: l.split("prediction: ")[1].strip() for l in open(f"{outdir}/test_tmp_pres.txt")}
    refs = {l.split(": ")[1].split(",")[0]: l.split("ground-truth: ")[1].strip() for l in open(f"{outdir}/test_tmp_refs.txt")}
    return {path[k]: (refs[k], pres[k], int(pres[k] == refs[k])) for k in pres}
def macro(pred):  # mean per-class accuracy
    by = {}
    for lab, _, h in pred.values(): by.setdefault(lab, []).append(h)
    return 100*np.mean([np.mean(v) for v in by.values()])
def log_rule(logf, n):
    L = [json.loads(l) for l in open(logf)]; d = np.array([x["dev_loss"] for x in L]); ma = np.array([d[max(0,i-79):i+1].mean() for i in range(len(d))])
    e = int(ma.argmin()); acc = L[e]["test_top1_acc_pi"]; k = round(acc*n/100); return e, acc, L[e]["test_top1_acc_pc"], k
def paired(a, b):
    keys = sorted(set(a) & set(b)); ha = np.array([a[k][2] for k in keys]); hb = np.array([b[k][2] for k in keys])
    diff = (ha - hb).mean()*100; boots = [(ha[i]-hb[i]).mean()*100 for i in (np.random.randint(0, len(keys), len(keys)) for _ in range(10000))]
    b01, b10 = int(((ha==0)&(hb==1)).sum()), int(((ha==1)&(hb==0)).sum()); p = binomtest(b10, b10+b01, 0.5).pvalue if b10+b01 else 1.0
    return len(keys), diff, np.percentile(boots, 2.5), np.percentile(boots, 97.5), b10, b01, p
U = "/data/mauricio/UniSign/output"; out = []; res = {}
cells = [("LSA64 (320 clips)", "Results/preds/v2_lsa64_bucket.csv", "Results/unisign_eval_lsa64", "Data/unisign_lsa64/labels.test", f"{U}/LSA64_ISLR_2000/log.txt", 320),
         ("PUCP-DGI305 38 glosses (140 clips)", "Results/preds/pucp38_pocketsign.csv", "Results/unisign_eval_dgi38", "Data/unisign_dgi38/labels.test", f"{U}/DGI305_ISLR_2000/log.txt", 140),
         ("PUCP-DGI305 30 glosses (107 clips)", "Results/preds/v2_pucp_bucket.csv", None, None, "Results/unisign_dgi30/log.txt", 107)]
for name, pcsv, udir, ulab, ulog, n in cells:
    pk = pocket(pcsv); k = sum(h for *_, h in pk.values()); lo, hi = wilson(k, n)
    e, uacc, upc, uk = log_rule(ulog, n); ulo, uhi = wilson(uk, n)
    r = {"pocket": {"acc": 100*k/n, "ci": [lo, hi], "macro": macro(pk)}, "unisign_same_rule": {"epoch": e, "acc": uacc, "ci": [ulo, uhi], "macro": upc}}
    out.append(f"### {name}\n| System | Checkpoint rule | Top-1 | 95% CI | Per-class |\n|---|---|---|---|---|")
    out.append(f"| PocketSign | min 80-epoch MA val loss | {100*k/n:.2f} ({k}/{n}) | {lo:.1f}-{hi:.1f} | {macro(pk):.2f} |")
    out.append(f"| Uni-Sign | same rule (epoch {e} of log) | {uacc:.2f} ({uk}/{n}) | {ulo:.1f}-{uhi:.1f} | {upc:.2f} |")
    if udir:
        uk2 = unisign(udir, ulab); k2 = sum(h for *_, h in uk2.values()); l2, h2 = wilson(k2, n); m, diff, blo, bhi, b10, b01, p = paired(pk, uk2)
        out.append(f"| Uni-Sign | saved checkpoint (best val acc) | {100*k2/n:.2f} ({k2}/{n}) | {l2:.1f}-{h2:.1f} | {macro(uk2):.2f} |")
        out.append(f"\nPaired on the {m} shared clips, PocketSign minus Uni-Sign (saved checkpoint): {diff:+.2f} points, bootstrap 95% CI {blo:+.1f} to {bhi:+.1f}; discordant clips {b10} won by PocketSign vs {b01} by Uni-Sign, exact McNemar p = {p:.3f}.\n")
        r["unisign_saved"] = {"acc": 100*k2/n, "ci": [l2, h2], "macro": macro(uk2)}; r["paired"] = {"n": m, "diff": diff, "ci": [blo, bhi], "b10": b10, "b01": b01, "p": p}
    else: out.append("\n(Uni-Sign 30-gloss run still training; paired test after it ends.)\n")
    res[name] = r
open("Results/table3_stats.md", "w").write("\n".join(out)); json.dump(res, open("Results/table3_stats.json", "w"), indent=1); print("\n".join(out))
