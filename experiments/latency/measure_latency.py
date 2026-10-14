"""Raw single-clip CPU latency samples for every verified checkpoint.

Keeps the FULL sample vector, not just summary statistics, so the paper can show
a latency distribution rather than a bare point estimate -- the canonical
efficiency papers (MobileNetV3, EfficientNet) report neither run count nor
dispersion, so this is cheap ground to take.

Measured at 1 thread and at the machine default. The 1-thread number is the one
the portability argument should quote: this host is a 64-core EPYC whose default
is 128 threads, which no edge device resembles. MobileNetV3 makes the same choice
explicitly ("We don't report multi-core inference time, since we find this setup
not very practical for mobile applications", Sec 6.1.2).

    cd final-code
    /home/va0906/.conda/envs/ctcdecode_env4/bin/python paper_assets/measure_latency.py
"""

import os
import re
import sys
import json
import time
import platform
import argparse

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from headtohead import (ARCH, GCN_KEYS, build_model, parse_run, stub)  # noqa: E402


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


@torch.no_grad()
def samples(model, key, seq_len, warmup, runs, device="cpu"):
    if hasattr(model, "keypoint_attention_map"):
        model.keypoint_attention_map = None      # plain attr; .to() never moves it
    model.eval().to(device)
    gcn = key in GCN_KEYS
    cuda = device.startswith("cuda")
    x = torch.randn(1, 50 if gcn else seq_len, 192, device=device)
    run = (lambda: model(x)) if gcn else (lambda: model(x, None))
    for _ in range(warmup):
        run()
    if cuda:
        torch.cuda.synchronize()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        run()
        if cuda:
            torch.cuda.synchronize()          # else we time the launch, not the work
        ts.append((time.perf_counter() - t0) * 1000.0)
    return ts


def stats(ts):
    return dict(samples=[round(t, 4) for t in ts],
                mean=float(np.mean(ts)), std=float(np.std(ts)),
                p50=float(np.percentile(ts, 50)),
                p95=float(np.percentile(ts, 95)),
                p05=float(np.percentile(ts, 5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--seq-len", type=int, default=None)
    args = ap.parse_args()
    stub()

    hh = json.load(open(f"{HERE}/headtohead.json"))
    seq = args.seq_len
    if seq is None:
        seq = int(json.load(open(f"{HERE}/bench.json"))["seq_median"]) \
            if os.path.exists(f"{HERE}/bench.json") else 64
    name2key = {v: k for k, v in ARCH.items()}
    default_threads = torch.get_num_threads()

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    out = dict(cpu=cpu_name(), gpu=gpu, torch=torch.__version__,
               python=platform.python_version(), seq_len=seq,
               runs=args.runs, warmup=args.warmup, batch=1,
               default_threads=default_threads, models={})
    print(f"{out['cpu']}  |  GPU {gpu}  |  torch {out['torch']}  |  "
          f"seq_len {seq}  |  batch 1  |  {args.runs} runs\n")
    print(f"  {'model':<20} {'1 thread p50':>13} {'p95':>8}   "
          f"{f'{default_threads}-thread p50':>15} {'p95':>8}   {'GPU p50':>9}")

    for name, rec in hh["models"].items():
        key = name2key[name]
        hp = parse_run(rec["run"])
        res = {}
        for threads in (1, default_threads):
            torch.set_num_threads(threads)
            res[f"t{threads}"] = stats(samples(build_model(key, 100, hp), key,
                                               seq, args.warmup, args.runs))
        torch.set_num_threads(default_threads)
        if gpu:
            res["gpu"] = stats(samples(build_model(key, 100, hp), key, seq,
                                       args.warmup, args.runs, "cuda:0"))
        out["models"][name] = dict(params=rec["params"], acc=rec["acc"], **res)
        a, b = res["t1"], res[f"t{default_threads}"]
        g = f"{res['gpu']['p50']:.2f}" if gpu else "--"
        print(f"  {name:<20} {a['p50']:>10.2f} ms {a['p95']:>7.2f}   "
              f"{b['p50']:>12.2f} ms {b['p95']:>7.2f}   {g:>6} ms")

    with open(f"{HERE}/latency.json", "w") as f:
        json.dump(out, f)
    print(f"\nwrote {HERE}/latency.json")


if __name__ == "__main__":
    main()
