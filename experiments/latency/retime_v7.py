"""Re-time the pose models of Table 5 / Figure 4 (paper version 7) with the checkpoints whose accuracy the paper reports
(WLASL100, 100-sign head), so every parameter count and time refers to the same trained model (Viviana, 2026-10-09).
Protocol of measure_latency.py: batch 1, T = 55 frames (50 for the graph models, their fixed collate length), 30 warm-up
and 300 timed runs, median; server CPU on 1 thread; server GPU with CUDA synchronisation. Also exports each model to ONNX
(opset 17) for the WebAssembly timing in a browser (wasm_bench/). Output: retime_v7.json, onnx_v7/<model>.onnx
    cd final-code && python paper_assets/retime_v7.py
"""
import os, sys, json, glob, time, platform
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]; os.chdir(ROOT)
from headtohead import build_model, parse_run, stub, GCN_KEYS
stub()
CK = f"{ROOT}/Results/checkpoints"
MODELS = [  # paper label, model key, checkpoint run (None: architecture only, weights irrelevant for timing)
    ("Encoder only", "cls_only_pos", "v2_wlasl100_bucket", None),   # PocketSign with the gate removed
    ("PocketSign", "signert", "v2_wlasl100_bucket", "v2_wlasl100_bucket"),
    ("GCN-BERT", "gcn_bert", "b_wlasl100_gcn_bert", "b_wlasl100_gcn_bert"),
    ("SiLT", "silt", "b_wlasl100_silt", "b_wlasl100_silt"),
    ("SPOTER", "spoter", "b_wlasl100_spoter", "b_wlasl100_spoter"),
    ("Pose-TGCN", "pose_tgcn", "b_wlasl100_pose_tgcn", "b_wlasl100_pose_tgcn")]
SEQ, WARM, RUNS, GPU = 55, 30, 300, os.environ.get("RETIME_GPU", "cuda:0")

class Wrap(torch.nn.Module):  # single-input forward for timing and ONNX export
    def __init__(self, m, gcn): super().__init__(); self.m, self.gcn = m, gcn
    def forward(self, x): return self.m(x) if self.gcn else self.m(x, None)

@torch.no_grad()
def timed(model, x, cuda):
    for _ in range(WARM): model(x)
    if cuda: torch.cuda.synchronize()
    ts = []
    for _ in range(RUNS):
        t0 = time.perf_counter(); model(x)
        if cuda: torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return {"p50": float(np.median(ts)), "p05": float(np.percentile(ts, 5)), "p95": float(np.percentile(ts, 95))}

out = {"cpu": platform.processor(), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(GPU) if torch.cuda.is_available() else None,
       "seq_len": SEQ, "seq_len_graph_models": 50, "warmup": WARM, "runs": RUNS, "batch": 1, "cpu_threads": 1, "statistic": "median", "models": {}}
with open("/proc/cpuinfo") as f: out["cpu"] = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
os.makedirs(f"{HERE}/onnx_v7", exist_ok=True)
for label, key, arch_run, weights_run in MODELS:
    d = glob.glob(f"{CK}/{arch_run}/*/*/")[0]; hp = parse_run(os.path.basename(d.rstrip("/")))
    m = build_model(key, 100, hp)
    if weights_run:
        sd = torch.load(glob.glob(f"{CK}/{weights_run}/*/*/checkpoint_best_loss_model_meanw.pth")[0], map_location="cpu", weights_only=False)["model_state_dict"]
        m.load_state_dict(sd, strict=True)
    if hasattr(m, "keypoint_attention_map"): m.keypoint_attention_map = None
    gcn = key in GCN_KEYS; w = Wrap(m, gcn).eval(); T = 50 if gcn else SEQ
    params = sum(p.numel() for p in m.parameters())
    torch.set_num_threads(1); cpu = timed(w, torch.randn(1, T, 192), False)
    gpu = None
    if out["gpu"]:
        if hasattr(m, "keypoint_attention_map"): m.keypoint_attention_map = None
        wg = Wrap(m, gcn).eval().to(GPU); gpu = timed(wg, torch.randn(1, T, 192, device=GPU), True); m.to("cpu")
    if hasattr(m, "keypoint_attention_map"): m.keypoint_attention_map = None
    onnx = f"{HERE}/onnx_v7/{label.replace(' ', '_')}.onnx"
    torch.onnx.export(Wrap(m, gcn).eval(), torch.randn(1, T, 192), onnx, input_names=["x"], output_names=["logits"], opset_version=17)
    out["models"][label] = {"key": key, "checkpoint": weights_run, "params": params, "T": T, "cpu_1thread": cpu, "gpu": gpu, "onnx": os.path.basename(onnx)}
    print(f"{label:13s} {params/1e6:6.3f}M  CPU(1 thread) {cpu['p50']:7.2f} ms  GPU {gpu['p50'] if gpu else float('nan'):6.2f} ms", flush=True)
OUTF = os.environ.get("RETIME_OUT", "retime_v7.json"); json.dump(out, open(f"{HERE}/{OUTF}", "w"), indent=1); print("wrote", OUTF)
