"""PocketSign paper, Table 5: per-sign inference time on a laptop.

Times the seven models of Table 5 with the paper's protocol: one clip (batch 1) of 55 frames (50 for the graph models
GCN-BERT and Pose-TGCN), 30 warm-up runs then 300 timed runs, median; CPU on ONE thread; GPU with synchronisation.
Uni-Sign_CSL is timed doing its own inference (pose encoder + mT5 4-beam decoding of the label) on a real test clip,
and its prediction is checked ("terminar").

    python time_laptop.py                 # everything, on every device this computer has (CPU, Apple GPU, NVIDIA GPU)
    python time_laptop.py --quick         # 3 warm-up + 10 runs, to check that everything works (a few minutes)
    python time_laptop.py --skip-unisign  # only the six small models

Writes results_<computer>.json next to this file. Send that file back.
"""
import argparse, json, os, platform, socket, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))


def sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL, timeout=10).decode().strip()
    except Exception:
        return None


def machine_info(torch):
    info = {"hostname": socket.gethostname(), "os": platform.platform(), "machine": platform.machine(),
            "python": sys.version.split()[0], "torch": torch.__version__}
    if sys.platform == "darwin":
        info["cpu"] = sh("sysctl -n machdep.cpu.brand_string")
        info["ram_gb"] = round(int(sh("sysctl -n hw.memsize") or 0) / 2**30, 1)
        info["model"] = sh("sysctl -n hw.model")
        info["on_battery"] = "Battery Power" in (sh("pmset -g batt") or "")
    elif sys.platform == "win32":  # the paper's laptop sentence needs the CPU's marketing name and the RAM
        info["cpu"] = sh('powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).Name"') or sh("wmic cpu get name") or platform.processor()
        info["ram_gb"] = round(int(sh('powershell -NoProfile -Command "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"') or 0) / 2**30, 1)
        info["model"] = sh('powershell -NoProfile -Command "(Get-CimInstance Win32_ComputerSystem).Model"')
    else:
        info["cpu"] = (sh("lscpu | grep 'Model name' | cut -d: -f2") or platform.processor() or "").strip()
        info["ram_gb"] = round(int((sh("grep MemTotal /proc/meminfo | awk '{print $2}'") or 0)) / 2**20, 1)
        info["model"] = sh("cat /sys/devices/virtual/dmi/id/product_name")
    if torch.cuda.is_available():
        info["cuda_gpu"] = torch.cuda.get_device_name(0)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        info["apple_gpu"] = "MPS available"
    return info


def sync(torch, device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def timed(torch, fn, device, warm, runs, label):
    with torch.no_grad():
        for _ in range(warm):
            fn()
        sync(torch, device)
        ts = []
        for i in range(runs):
            t0 = time.perf_counter()
            fn()
            sync(torch, device)
            ts.append((time.perf_counter() - t0) * 1000)
            if runs >= 50 and (i + 1) % 50 == 0:
                print(f"      {label}: {i + 1}/{runs} runs, median so far {statistics.median(ts):.2f} ms", flush=True)
    ts.sort()
    return {"p50": statistics.median(ts), "p05": ts[int(0.05 * len(ts))], "p95": ts[min(len(ts) - 1, int(0.95 * len(ts)))], "runs": runs, "warmup": warm}


def pose_models(torch, devices, warm, runs, out):
    meta = json.load(open(os.path.join(HERE, "pose_models", "models.json")))
    for m in meta:
        for dev in devices:
            key = f"{m['name']} | {dev}"
            try:
                if dev == "cpu":
                    torch.set_num_threads(1)
                model = torch.jit.load(os.path.join(HERE, "pose_models", m["file"]), map_location="cpu").to(dev).eval()
                x = torch.randn(1, m["T"], 192).to(dev)
                r = timed(torch, lambda: model(x), dev, warm, runs, key)
                r["params"] = m["params"]
                out["results"][key] = r
                print(f"  {key:28s} {r['p50']:9.2f} ms", flush=True)
            except Exception as e:
                out["results"][key] = {"error": f"{type(e).__name__}: {e}"[:300]}
                print(f"  {key:28s} FAILED: {type(e).__name__}: {str(e)[:120]}", flush=True)
            save(out)


def unisign(torch, devices, warm, runs, out):
    import argparse as ap
    import numpy as np
    sys.path.insert(0, os.path.join(HERE, "unisign"))
    from models import Uni_Sign
    print("  loading Uni-Sign (2.3 GB, about a minute)...", flush=True)
    t0 = time.perf_counter()
    model = Uni_Sign(args=ap.Namespace(dataset="WLASL", hidden_dim=256, label_smoothing=0.2, rgb_support=False))
    res = model.load_state_dict(torch.load(os.path.join(HERE, "unisign", "pose_parts.pth"), map_location="cpu"), strict=False)
    assert not res.unexpected_keys and all(k.startswith("mt5_model.") for k in res.missing_keys), res
    model = model.float().eval()
    out["unisign_load_s"] = round(time.perf_counter() - t0, 1)
    shapes = {"body": (1, 55, 9, 3), "left": (1, 55, 21, 3), "right": (1, 55, 21, 3), "face_all": (1, 55, 18, 3)}
    clip = {k: torch.from_numpy(np.fromfile(os.path.join(HERE, "inputs", f"in_{k}.bin"), dtype=np.float32).reshape(s)) for k, s in shapes.items()}
    ref = json.load(open(os.path.join(HERE, "inputs", "ref.json")))

    def predict(m, x):  # Uni-Sign's own inference: pose encoder + prompt -> mT5 generate, 4 beams (its evaluate())
        feats, body = [], None
        for part in m.modes:
            g = m.gcn_modules[part](m.proj_linear[part](x[part]).permute(0, 3, 1, 2))
            if part == "body":
                body = g
            elif part == "left":
                g = g + body[..., -2][..., None]
            elif part == "right":
                g = g + body[..., -1][..., None]
            else:
                g = g + body[..., 0][..., None]
            feats.append(m.fusion_gcn_modules[part](g).mean(-1).transpose(1, 2))
        emb = m.pose_proj(torch.cat(feats, dim=-1) + m.part_para)
        pre = m.mt5_tokenizer([f"Translate sign language video to {m.lang}: "], return_tensors="pt").to(emb.device)
        emb = torch.cat([m.mt5_model.encoder.embed_tokens(pre["input_ids"]), emb], dim=1)
        mask = torch.cat([pre["attention_mask"], torch.ones(1, emb.shape[1] - pre["input_ids"].shape[1], dtype=torch.long, device=emb.device)], dim=1)
        return m.mt5_model.generate(inputs_embeds=emb, attention_mask=mask, max_new_tokens=100, num_beams=4)

    for dev in devices:
        key = f"Uni-Sign_CSL | {dev}"
        try:
            if dev == "cpu":
                torch.set_num_threads(1)
            m = model.to(dev)
            x = {k: v.to(dev) for k, v in clip.items()}
            with torch.no_grad():
                ids = predict(m, x)[0].tolist()
            text = m.mt5_tokenizer.decode(ids, skip_special_tokens=True)
            print(f"  {key}: predicts '{text}' (expected '{ref['ref_text']}'), now timing; one prediction takes seconds, be patient", flush=True)
            r = timed(torch, lambda: predict(m, x), dev, warm, runs, key)
            r.update({"prediction": text, "prediction_ok": ids == ref["ref_ids"]})
            out["results"][key] = r
            print(f"  {key:28s} {r['p50']:9.2f} ms", flush=True)
        except Exception as e:
            out["results"][key] = {"error": f"{type(e).__name__}: {e}"[:300]}
            print(f"  {key:28s} FAILED: {type(e).__name__}: {str(e)[:120]}", flush=True)
        save(out)
        model = model.to("cpu")


def save(out):
    json.dump(out, open(out["_file"], "w"), indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="3 warm-up + 10 runs, to test the setup")
    p.add_argument("--skip-unisign", action="store_true")
    p.add_argument("--devices", default="auto", help="comma list from cpu,mps,cuda (default: all available)")
    a = p.parse_args()
    if sys.platform == "darwin":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    warm, runs = (3, 10) if a.quick else (30, 300)
    if a.devices == "auto":
        devices = ["cpu"]
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            devices.append("mps")
        if torch.cuda.is_available():
            devices.append("cuda")
    else:
        devices = a.devices.split(",")
    name = socket.gethostname().split(".")[0].replace(" ", "_")
    out = {"_file": os.path.join(HERE, f"results_{name}{'_quick' if a.quick else ''}.json"), "machine": machine_info(torch),
           "protocol": f"batch 1, T=55 (50 for GCN-BERT/Pose-TGCN), {warm} warm-up + {runs} runs, median; CPU 1 thread",
           "devices": devices, "results": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        import transformers
        out["machine"]["transformers"] = transformers.__version__
    except Exception:
        pass
    print(f"Devices: {devices}   ({'QUICK TEST' if a.quick else 'full protocol'})\nSmall models:", flush=True)
    pose_models(torch, devices, warm, runs, out)
    if not a.skip_unisign:
        print("Uni-Sign:", flush=True)
        unisign(torch, devices, warm, runs, out)
    out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save(out)
    print(f"\nDone. Send this file back: {out['_file']}")


if __name__ == "__main__":
    main()
