"""Build the laptop timing package (Viviana, 2026-10-11): the six pose models of Table 5 as TorchScript (no project code needed)
from the same trained WLASL100 checkpoints as retime_v7.py. Output: /data/va0906/laptop_bench/pose_models/<name>.pt + models.json"""
import os, sys, glob, json, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [ROOT, HERE]; os.chdir(ROOT)
from headtohead import build_model, parse_run, stub, GCN_KEYS
stub(); torch.set_num_threads(2)
CK = f"{ROOT}/Results/checkpoints"; OUT = "/data/va0906/laptop_bench/pose_models"
MODELS = [("Encoder only", "cls_only_pos", "v2_wlasl100_bucket", None), ("PocketSign", "signert", "v2_wlasl100_bucket", "v2_wlasl100_bucket"),
          ("SiLT", "silt", "b_wlasl100_silt", "b_wlasl100_silt"), ("SPOTER", "spoter", "b_wlasl100_spoter", "b_wlasl100_spoter"),
          ("GCN-BERT", "gcn_bert", "b_wlasl100_gcn_bert", "b_wlasl100_gcn_bert"), ("Pose-TGCN", "pose_tgcn", "b_wlasl100_pose_tgcn", "b_wlasl100_pose_tgcn")]
class Wrap(torch.nn.Module):
    def __init__(self, m, gcn): super().__init__(); self.m, self.gcn = m, gcn
    def forward(self, x): return self.m(x) if self.gcn else self.m(x, None)
meta = []
for label, key, arch, weights in MODELS:
    d = glob.glob(f"{CK}/{arch}/*/*/")[0]; m = build_model(key, 100, parse_run(os.path.basename(d.rstrip("/"))))
    if weights: m.load_state_dict(torch.load(glob.glob(f"{CK}/{weights}/*/*/checkpoint_best_loss_model_meanw.pth")[0], map_location="cpu", weights_only=False)["model_state_dict"], strict=True)
    if hasattr(m, "keypoint_attention_map"): m.keypoint_attention_map = None
    gcn = key in GCN_KEYS; T = 50 if gcn else 55; w = Wrap(m, gcn).eval(); x = torch.randn(1, T, 192)
    with torch.no_grad():
        ts = torch.jit.trace(w, x, check_trace=False)
        if hasattr(m, "keypoint_attention_map"): m.keypoint_attention_map = None
        err = float((ts(x) - w(x)).abs().max())
    fn = label.replace(" ", "_") + ".pt"; ts.save(f"{OUT}/{fn}")
    meta.append({"name": label, "file": fn, "T": T, "params": sum(p.numel() for p in m.parameters()), "trace_check_maxdiff": err})
    print(f"{label:13s} T={T} params={meta[-1]['params']:,} trace diff {err:.2e}")
json.dump(meta, open(f"{OUT}/models.json", "w"), indent=1)
