"""Collect every number version 5 needs from the run folders: mean +- std over seeds per table cell, and what is still missing.
usage: /data/va0906/envs/signert_env/bin/python scripts/collect_v5.py  -> prints markdown and writes results_v5.json next to the paper"""
import glob, json, os, statistics as st
R = "/home/va0906/SignBer/final-code/Results/checkpoints"
def top1(run, key="test_loss_Per-Inst Top-1"):
    f = glob.glob(f"{R}/{run}/*/*/final_metrics.json")
    return round(json.load(open(f[0]))[key] * 100, 2) if f else None
def cell(runs):
    v = [top1(r) for r in runs]; got = [x for x in v if x is not None]
    return {"runs": dict(zip(runs, v)), "n": len(got), "mean": round(st.mean(got), 2) if got else None,
            "std": round(st.stdev(got), 2) if len(got) > 1 else None}
S = (379, 380, 381)
T = {}
# Table 3 / Table 4: PocketSign
T["pocket_pucp"] = cell(["v2_pucp_bucket", "v5_pucp_s380", "v5_pucp_s381"])
T["pocket_lsa64"] = cell(["v2_lsa64_bucket", "ls64_s380", "ls64_s381", "ls64_s382"])
# Table 4: baselines, same harness, three seeds on PUCP and LSA64
for c in ("pucp", "lsa64"):
    for m in ("spoter", "silt", "gcn_bert"):
        T[f"{m}_{c}"] = cell([f"v5_{c}_{m}_s{s}" for s in S])
# Table 4: baselines in our harness on the ASL corpora (seed 379)
T["spoter_wlasl100"] = cell(["v5_wlasl100_spoter"]); T["silt_wlasl100"] = cell(["b_wlasl100_silt"])
T["gcn_bert_wlasl100"] = cell(["v5_wlasl100_gcn_bert"]); T["pose_tgcn_wlasl100"] = cell(["b_wlasl100_pose_tgcn"])
for m in ("spoter", "silt", "gcn_bert"):
    T[f"{m}_msasl100"] = cell([f"v5_msasl100_{m}"]); T[f"{m}_aslcit100"] = cell([f"v5_aslcit100_{m}"])
T["pocket_wlasl100"] = cell(["v2_wlasl100_bucket"]); T["pocket_msasl100"] = cell(["v2_msasl100_bucket"]); T["pocket_aslcit100"] = cell(["v2_aslcit100_bucket"])
# Table 6: gate sweep, three seeds (seed 379 = the t6_* runs)
M = {"meanpool": "encoder_only_pos", "meanpool_gate": "encoder_only_pos_attmap", "cls": "cls_only_pos", "cls_gate": "signert"}
for c in ("pucp", "lsa64", "wlasl100"):
    for tag, model in M.items():
        first = f"t6_{c}_{model}" if c != "wlasl100" else None
        runs = ([first] if first else []) + [f"v5_t6_{c}_{tag}_s{s}" for s in (380, 381)]
        T[f"t6_{c}_{tag}"] = cell(runs)
# gate controls (seed 379, 2,000 epochs)
for c in ("pucp", "lsa64", "wlasl100"):
    T[f"ctl_{c}_staticgate"] = cell([f"v5_ctl_{c}_staticgate"]); T[f"ctl_{c}_nogate_ffn128"] = cell([f"v5_ctl_{c}_nogate_ffn128"])
# augmentation ablation, three seeds (379 = the pf_aug_* runs of Table 7; full = pf/bd seeds)
# one recipe for the whole seeded ablation: 2,000 epochs, no length bucketing (seed 379 = pf_* runs)
T["aug_full"] = cell(["pf_pucp_fixed", "v5_aug_full_s380", "v5_aug_full_s381"])
T["aug_nodrop"] = cell(["pf_aug_nodrop", "v5_aug_nodrop_s380", "v5_aug_nodrop_s381"])

for cond in ("none", "nomixup", "spatial", "temporal"):
    T[f"aug_{cond}"] = cell([f"pf_aug_{cond}"] + [f"v5_aug_{cond}_s{s}" for s in (380, 381)])
# baseline learning-rate sweep on PUCP
for m in ("spoter", "silt", "gcn_bert"):
    for lr in ("0003", "003"): T[f"lr_{m}_{lr}"] = cell([f"v5_pucp_{m}_lr{lr}"])
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_v5.json"); json.dump(T, open(out, "w"), indent=1)
done = sum(1 for v in T.values() for x in v["runs"].values() if x is not None); total = sum(len(v["runs"]) for v in T.values())
print(f"{done}/{total} runs available\n")
for k, v in T.items():
    ms = f"{v['mean']:.2f}" + (f" +- {v['std']:.2f}" if v["std"] is not None else "") if v["mean"] is not None else "--"
    print(f"{k:28s} n={v['n']}/{len(v['runs'])}  {ms:16s} {v['runs']}")
