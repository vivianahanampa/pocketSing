"""Status and results of every run the paper is waiting for (violet items), 2026-10-12.
Reads final_metrics.json (test_loss_acc = test top-1 at the paper's checkpoint rule) and the Uni-Sign logs.
usage: python3 collect_review_runs.py            -> table on stdout, and review_runs.json next to this file"""
import glob, json, os, statistics as st

FC = "/home/va0906/SignBer/final-code/Results/checkpoints"
PS = "/home/va0906/SignBer/Pocket-sign/Results/checkpoints"
RUNS = {  # group -> list of (run name, checkpoint root)
    "WLASL100 PocketSign s380/s381": [("v2_wlasl100_bucket_s380", FC), ("v2_wlasl100_bucket_s381", FC)],
    "WLASL100 no-gate (cls_only_pos) s379": [("v2_wlasl100_bucket_nogate", FC)],
    "PUCP-132 no-gate (cls_only_pos) s379": [("fo_p132_nogate_s379", PS)],
    **{f"WLASL100 {m} s380/s381": [(f"b_wlasl100_{m}_s380", FC), (f"b_wlasl100_{m}_s381", FC)] for m in ["spoter", "silt", "gcn_bert", "pose_tgcn"]},
    **{f"MSASL100 {m} s379": [(f"b_msasl100_{m}", FC)] for m in ["spoter", "silt", "gcn_bert", "pose_tgcn"]},
    "PUCP-132 Pose-TGCN s379-381": [(f"fo_p132_base_pose_tgcn_s{s}", FC) for s in (379, 380, 381)],
    "LSA64 Pose-TGCN s379": [("fo_lsa64_base_pose_tgcn_s379", FC)],
}
UNI = {"Uni-Sign 20-epoch LSA64": "/home/va0906/SignBer/Pocket-sign/Results/unisign_20ep/lsa64_s42/log.txt",
       "Uni-Sign 20-epoch PUCP-132": "/home/va0906/SignBer/Pocket-sign/Results/unisign_20ep/pucp132_s42/log.txt",
       "Uni-Sign PUCP-132 s42 (200 of 2,000 epochs)": "/home/va0906/SignBer/Pocket-sign/Results/unisign_seeds/pucp132_s42/log.txt"}


def metrics(name, root):
    f = glob.glob(f"{root}/{name}/*/*/final_metrics.json")
    if not f:
        return None
    d = json.load(open(f[0]))
    return {"top1": 100 * d["test_loss_acc"], "top5": 100 * d["test_loss_top5_acc"], "epoch": d.get("epoch")}


out = {}
for g, runs in RUNS.items():
    res = [(n, metrics(n, r)) for n, r in runs]
    done = [m for _, m in res if m]
    row = {"done": f"{len(done)}/{len(runs)}", "runs": {n: m for n, m in res}}
    if len(done) >= 2:
        row["mean_top1"] = st.mean(m["top1"] for m in done); row["std_top1"] = st.stdev(m["top1"] for m in done)
    out[g] = row
    vals = ", ".join(f"{n.split('_')[-1]}={m['top1']:.2f}/{m['top5']:.2f}" for n, m in res if m) or "-"
    print(f"{g:45s} {row['done']:>4s}  {vals}")
for g, logf in UNI.items():
    if not os.path.exists(logf):
        print(f"{g:45s} not started"); continue
    L = [json.loads(l) for l in open(logf)]
    best = max(range(len(L)), key=lambda i: L[i]["dev_top1_acc_pi"])
    out[g] = {"epochs": len(L), "best_val_epoch": best, "best_val_dev": L[best]["dev_top1_acc_pi"], "test_at_best_val": L[best]["test_top1_acc_pi"],
              "test_last": L[-1]["test_top1_acc_pi"]}
    print(f"{g:45s} {len(L):>4d} ep  best-val epoch {best}: test {L[best]['test_top1_acc_pi']:.2f}; last {L[-1]['test_top1_acc_pi']:.2f}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "review_runs.json"), "w"), indent=1)
