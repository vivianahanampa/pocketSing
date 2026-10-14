"""Re-time Uni-Sign_CSL (Table 5) with the protocol of retime_v7.py (Viviana, 2026-10-10): batch 1, T = 55 frames, 30 warm-up
and 300 timed runs, median; server CPU on 1 thread; server GPU with CUDA synchronisation; single precision.
One prediction = Uni-Sign's own ISLR inference (fine_tuning.evaluate): pose encoder -> mT5 generate (4 beams, max 100 new tokens).
Weights: our PUCP-132 fine-tune (best_checkpoint.pth); input: the PUCP-132 test clip closest to 55 frames, resampled to 55.
Run under PyTorch 1.13.1 like the other rows (transformers 4.40 added through PYTHONPATH, the env itself is unchanged):
    PYTHONPATH=<dir with transformers> ~/.conda/envs/ctcdecode_env4/bin/python paper_assets/retime_unisign_v7.py
Env: RETIME_GPU (default cuda:0), RETIME_OUT (default retime_unisign_v7.json), RETIME_RUNS (default 300)."""
import ast, os, sys, json, time, pickle, argparse, glob
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
US = "/home/va0906/SignBer/Pocket-sign/unisign"; sys.path.insert(0, US); os.chdir(US)
DATA = "/home/va0906/SignBer/Pocket-sign/Data/unisign_combined132"
CKPT = "/home/va0906/SignBer/Pocket-sign/Results/unisign_combined132_2000ep/best_checkpoint.pth"
SEQ, WARM, RUNS, GPU = 55, 30, int(os.environ.get("RETIME_RUNS", 300)), os.environ.get("RETIME_GPU", "cuda:0")
from models import Uni_Sign

# load_part_kp / crop_scale taken verbatim from datasets.py (which imports decord and deepspeed, absent here)
import copy; src = open(f"{US}/datasets.py").read(); ns = {"np": np, "torch": torch, "copy": copy}
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in ("crop_scale", "load_part_kp"): exec(ast.get_source_segment(src, node), ns)

import gzip; labels = pickle.load(gzip.open(f"{DATA}/labels.test"))
lens = {k: len(pickle.load(open(f"{DATA}/pose/test/{v['video_path'].replace('.mp4', '.pkl')}", "rb"))["scores"]) for k, v in labels.items()}
key = min(lens, key=lambda k: (abs(lens[k] - SEQ), k)); s = labels[key]
pose = pickle.load(open(f"{DATA}/pose/test/{s['video_path'].replace('.mp4', '.pkl')}", "rb"))
idx = np.linspace(0, lens[key] - 1, SEQ).round().astype(int)
kp = ns["load_part_kp"]([pose["keypoints"][i] for i in idx], [pose["scores"][i] for i in idx])
x = {p: kp[p][None].float() for p in kp}; x["attention_mask"] = torch.ones(1, SEQ, dtype=torch.long)

args = argparse.Namespace(dataset="WLASL", hidden_dim=256, label_smoothing=0.2, rgb_support=False)
model = Uni_Sign(args=args)
print(model.load_state_dict(torch.load(CKPT, map_location="cpu")["model"], strict=True))
model = model.float().eval()
params = sum(p.numel() for p in model.parameters()); unique = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())

@torch.no_grad()
def predict(m, x):
    """Uni_Sign.forward up to inputs_embeds (pose branch + prompt), without the training loss pass, then generate."""
    feats, body = [], None
    for part in m.modes:
        g = m.gcn_modules[part](m.proj_linear[part](x[part]).permute(0, 3, 1, 2))
        if part == "body": body = g
        elif part == "left": g = g + body[..., -2][..., None]
        elif part == "right": g = g + body[..., -1][..., None]
        else: g = g + body[..., 0][..., None]
        feats.append(m.fusion_gcn_modules[part](g).mean(-1).transpose(1, 2))
    emb = m.pose_proj(torch.cat(feats, dim=-1) + m.part_para)
    pre = m.mt5_tokenizer([f"Translate sign language video to {m.lang}: "], return_tensors="pt").to(emb.device)
    emb = torch.cat([m.mt5_model.encoder.embed_tokens(pre["input_ids"]), emb], dim=1)
    mask = torch.cat([pre["attention_mask"], x["attention_mask"]], dim=1)
    return m.mt5_model.generate(inputs_embeds=emb, attention_mask=mask, max_new_tokens=100, num_beams=4)

def timed(m, x, cuda):
    for _ in range(WARM): out = predict(m, x)
    if cuda: torch.cuda.synchronize()
    ts = []
    for _ in range(RUNS):
        t0 = time.perf_counter(); out = predict(m, x)
        if cuda: torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return {"p50": float(np.median(ts)), "p05": float(np.percentile(ts, 5)), "p95": float(np.percentile(ts, 95))}, out

torch.set_num_threads(1); cpu, out = timed(model, x, False)
pred = model.mt5_tokenizer.batch_decode(out, skip_special_tokens=True)[0]
print(f"clip {s['video_path']} ({lens[key]} frames -> {SEQ}), label '{s['text']}', predicted '{pred}', {out.shape[1]} output tokens")
print(f"CPU (1 thread) {cpu['p50']:.2f} ms", flush=True)
mg = model.to(GPU); xg = {k: v.to(GPU) for k, v in x.items()}
gpu, _ = timed(mg, xg, True); print(f"GPU {gpu['p50']:.2f} ms")
with open("/proc/cpuinfo") as f: cpu_name = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
R = {"model": "Uni-Sign_CSL (PUCP-132 fine-tune)", "checkpoint": CKPT, "torch": torch.__version__, "cpu": cpu_name, "gpu": torch.cuda.get_device_name(GPU),
     "params": params, "unique_params": unique, "seq_len": SEQ, "warmup": WARM, "runs": RUNS, "batch": 1, "cpu_threads": 1, "statistic": "median",
     "inference": "pose encoder + mT5 generate (num_beams 4, max_new_tokens 100), as fine_tuning.evaluate", "clip": s["video_path"],
     "clip_frames": lens[key], "label": s["text"], "prediction": pred, "output_tokens": int(out.shape[1]), "cpu_1thread": cpu, "gpu_fp32": gpu}
OUTF = os.environ.get("RETIME_OUT", "retime_unisign_v7.json"); json.dump(R, open(f"{HERE}/{OUTF}", "w"), indent=1); print("wrote", OUTF)
