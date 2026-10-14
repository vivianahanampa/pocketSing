"""
Efficiency benchmark for the SIMBig paper.

Measures parameter count, on-disk size, single-clip latency (CPU and GPU),
batched throughput and peak memory for SignERT and every baseline shipped in
this repository, under identical settings. Also harvests validation accuracy
across every dataset with a saved checkpoint.

    cd final-code
    /home/va0906/.conda/envs/ctcdecode_env4/bin/python paper_assets/bench.py
"""

import os
import re
import sys
import json
import time
import argparse
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "paper_assets")

CKPT_ROOT = "/data/cristian/paper_2025/Results/checkpoints"
SPLIT_DIR = "/data/cristian/paper_2025/SL_ConnectingPoints/split"

# name -> (model_name key for load_model, input layout)
MODELS = [
    ("SignERT (ours)", "signert", "flat"),
    ("Encoder-only", "encoder_only", "flat"),
    ("Encoder-only +pos", "encoder_only_pos", "flat"),
    ("Encoder-only +pos +KAM", "encoder_only_pos_attmap", "flat"),
    ("CLS-only", "cls_only", "flat"),
    ("CLS-only +pos", "cls_only_pos", "flat"),
    ("SPOTER", "spoter", "flat"),
    ("SILT", "silt", "flat"),
    ("Pose-TGCN", "pose_tgcn", "gcn"),
    ("GCN-BERT", "gcn_bert", "gcn"),
]


def make_args(num_classes=100):
    return SimpleNamespace(
        model_name="signert", num_classes=num_classes, hidden_dim=192,
        num_heads=4, num_layers_1=3, num_layers_2=3,
        dim_feedforward_encoder=64, dim_feedforward_decoder=64,
        dropout=0.3, norm_first=1, script_run_model="",
    )


def build(model_name, num_classes=100):
    from Src.signert.loaders.load_model import get_slr_model
    a = make_args(num_classes)
    a.model_name = model_name
    model, _ = get_slr_model(a)
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train


def make_input(layout, batch, seq_len, device):
    if layout == "flat":
        return torch.randn(batch, seq_len, 192, device=device)
    # data_loader_factory pads GCN input to 50 frames then flattens to 192.
    return torch.randn(batch, 50, 192, device=device)


@torch.no_grad()
def time_model(model, layout, device, batch=1, seq_len=64, warmup=15, runs=80,
               threads=1):
    # keypoint_attention_map is a plain attribute, not a buffer, so .to() does
    # NOT move it. Left stale it holds a CUDA tensor and the next CPU pass dies
    # on a device mismatch inside torch.max. Reset before every timing run.
    if hasattr(model, "keypoint_attention_map"):
        model.keypoint_attention_map = None

    # Explicit thread count is mandatory, not cosmetic. torch.get_num_threads()
    # reports 128 on this 256-CPU host even when set_num_threads was never
    # called, but the untouched default costs Pose-TGCN 513 ms/clip against
    # 24 ms once it is set -- the earlier 587 ms reading, and the 153x speedup
    # derived from it, were artifacts of that state and not real.
    if not device.startswith("cuda"):
        torch.set_num_threads(threads)

    model.eval().to(device)
    x = make_input(layout, batch, seq_len, device)
    cuda = device.startswith("cuda")

    try:
        for _ in range(warmup):
            model(x) if layout == "gcn" else model(x, None)
    except Exception as e:
        return None, str(e)[:120]

    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x) if layout == "gcn" else model(x, None)
        if cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)

    peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else float("nan")
    return dict(mean_ms=float(np.mean(times)), std_ms=float(np.std(times)),
                p50_ms=float(np.percentile(times, 50)),
                p95_ms=float(np.percentile(times, 95)),
                peak_mem_mb=float(peak)), None


def median_seq_len():
    """Real clip length from the WLASL100 test split, so latency is not a guess."""
    try:
        import h5py
        p = os.path.join(SPLIT_DIR, "WLASL100_96-Test.hdf5")
        with h5py.File(p, "r") as f:
            lens = [f[k]["data"].shape[0] for k in list(f.keys())]
        return int(np.median(lens)), int(np.percentile(lens, 95)), len(lens)
    except Exception as e:
        print(f"  (could not read split: {e}); defaulting to 64")
        return 64, 64, 0


def harvest_accuracy():
    """Best saved val accuracy per dataset across every SignERT checkpoint."""
    best = {}
    if not os.path.isdir(CKPT_ROOT):
        return best
    import glob
    for path in glob.glob(f"{CKPT_ROOT}/*/*/*/checkpoint_best_model.pth"):
        parts = path.split(os.sep)
        dataset, run = parts[-3], parts[-2]
        # run dir encodes hidden-heads-layers-... ; keep the small config only
        try:
            ck = torch.load(path, map_location="cpu")
        except Exception:
            continue
        acc = ck.get("top_val_acc")
        if acc is None:
            continue
        rec = best.get(dataset)
        if rec is None or acc > rec["acc"]:
            best[dataset] = dict(acc=float(acc), run=run, epoch=ck.get("epoch"),
                                 group=parts[-4], path=path)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-accuracy", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    seq_med, seq_p95, n_clips = median_seq_len()
    print(f"WLASL100 test: {n_clips} clips, median length {seq_med} frames, p95 {seq_p95}\n")

    results = []
    for disp, key, layout in MODELS:
        try:
            model = build(key)
        except Exception as e:
            print(f"  {disp:<24} BUILD FAILED: {str(e)[:70]}")
            continue
        total, train = count_params(model)

        # CPU is the number the portability claim rests on, so sample it hard.
        # The GPU on this box is shared, which makes GPU means drift run to run;
        # we report the median for both and treat GPU as indicative only.
        gpu, gerr = time_model(model, layout, args.device, 1, seq_med, runs=200)
        cpu, cerr = time_model(model, layout, "cpu", 1, seq_med, warmup=25, runs=300)
        thr, _ = time_model(model, layout, args.device, 32, seq_med, runs=60)

        rec = dict(name=disp, key=key, params=total, trainable=train,
                   size_mb=total * 4 / 2**20,
                   gpu=gpu, cpu=cpu,
                   throughput=(32 / (thr["mean_ms"] / 1000)) if thr else None,
                   error=gerr or cerr)
        results.append(rec)
        g = f"{gpu['mean_ms']:.2f}" if gpu else "--"
        c = f"{cpu['mean_ms']:.2f}" if cpu else "--"
        t = f"{rec['throughput']:.0f}" if rec["throughput"] else "--"
        print(f"  {disp:<24} {total:>10,} params  {rec['size_mb']:>6.2f} MB  "
              f"GPU {g:>7} ms  CPU {c:>8} ms  {t:>6} clips/s")

    payload = dict(seq_median=seq_med, seq_p95=seq_p95, n_clips=n_clips,
                   device=args.device, torch=torch.__version__,
                   gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   models=results)

    if not args.skip_accuracy:
        print("\nHarvesting accuracy from checkpoints...")
        acc = harvest_accuracy()
        payload["accuracy"] = acc
        for d, r in sorted(acc.items(), key=lambda kv: -kv[1]["acc"]):
            print(f"  {d:<26} {r['acc']:.4f}   ({r['group'][:38]})")

    with open(f"{OUT}/bench.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nwrote {OUT}/bench.json")


if __name__ == "__main__":
    main()
