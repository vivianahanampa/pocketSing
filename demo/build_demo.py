"""Build the files of the browser demo (demo/site/) for one corpus.

    python demo/build_demo.py --corpus pucp132 --checkpoint <run dir or .pth> --test_hdf5 <prefix>-Test.hdf5 \
        --labels <dict_labels_dataset.json> --name "PUCP-132 (Peruvian SL)"

Steps
  1. Reference: every test clip through the training code's own test pipeline (SignertDataset with the paper
     recipe's flags, so the three frame filters run exactly as in evaluation) and the PyTorch model.
  2. Export the model to ONNX with a variable number of frames and a second output, the keypoint gate (192 values).
  3. Check: every test clip through a NumPy copy of the browser's preprocessing (site/app.js) and ONNX Runtime.
     Top-1 must agree with step 1 on every clip; the accuracy is printed next to final_metrics.json.
  4. Samples: one clip per class for a fixed random subset of classes, stored as raw float32 keypoints
     (site/data/<corpus>/clips.bin) plus an index (clips.json) with the reference top-5 for the page's self-test.
"""
import argparse, glob, json, os, sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from Src.signert.training.utils.parameters import get_default_args  # noqa: E402
from Src.signert.models.signert import SignERT  # noqa: E402
from Src.signert.models.others.utils.pooling import masked_mean  # noqa: E402
from Src.datasets.dataset import SignertDataset  # noqa: E402

# Frame filters, same defaults as Src/signert/training/utils/parameters.py (the paper recipe does not change them)
HAND_T, ZERO_T, MOV_T, MAX_T = 0.25, 0.75, 0.0005, 300


def recipe_args(ncls, test_path):
    parser = argparse.ArgumentParser(parents=[get_default_args()], add_help=False)
    return parser.parse_args([
        "--model_name=signert", f"--num_classes={ncls}", "--hidden_dim=192", "--num_heads=4", "--num_layers_1=3",
        "--dim_feedforward_encoder=64", "--is_right_dominant=1", "--train_augmentation=0",
        f"--testing_set_path={test_path}"])


def load_model(ckpt, ncls):
    m = SignERT(num_classes=ncls, hidden_dim=192, num_heads=4, num_layers=3, dim_feedforward=64)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
    m.load_state_dict(sd)
    return m.eval()


class DemoWrap(torch.nn.Module):
    """x [1, T, 192] (already filtered and centred) -> logits [1, C], gate [1, 192].

    Same computation as SignERT.forward in eval mode (dropout off, one unpadded clip), written with plain tensor ops:
    tracing nn.MultiheadAttention bakes the example's sequence length into its reshapes, so an export of the module
    itself only accepts clips of that one length. Step 3 checks this wrapper against the model on every test clip.
    """

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("pe", m.positional_encoder.pe[:, :MAX_T].clone())  # clips are capped at MAX_T frames

    def forward(self, x):
        m = self.m
        gate = m.importance_predictor(masked_mean(x, None, keepdim=True))  # [1, 1, D]
        h = x * gate
        h = h * m.positional_encoder.scale + self.pe[:, : h.shape[1]]
        h = torch.cat([m.cls_token, h], dim=1)
        for layer in m.encoder.layers:  # norm_first=True, GELU
            att = layer.self_attn
            nh = att.num_heads
            y = layer.norm1(h)
            q, k, v = torch.nn.functional.linear(y, att.in_proj_weight, att.in_proj_bias).chunk(3, dim=-1)
            q, k, v = (t.reshape(1, -1, nh, t.shape[-1] // nh).transpose(1, 2) for t in (q, k, v))  # [1, H, T, d]
            w = torch.softmax(q @ k.transpose(-1, -2) / (q.shape[-1] ** 0.5), dim=-1)
            y = (w @ v).transpose(1, 2).reshape(1, -1, h.shape[-1])
            h = h + att.out_proj(y)
            h = h + layer.linear2(torch.nn.functional.gelu(layer.linear1(layer.norm2(h))))
        if m.encoder.norm is not None:
            h = m.encoder.norm(h)
        return m.linear_class(h[:, 0]), gate[:, 0]


def browser_preprocess(clip, left, right):
    """NumPy copy of preprocess() in site/app.js. clip: [T, 96, 2] raw coordinates in [0, 1]."""
    x = clip
    # 1. frames where at least one hand is visible
    ml = np.abs(x[:, left]).mean(axis=(1, 2)); mr = np.abs(x[:, right]).mean(axis=(1, 2))
    keep = (ml > HAND_T) | (mr > HAND_T)
    x = x[keep] if keep.sum() >= 2 else x[:2]
    # 2. frames with fewer than 75% of keypoints at (0, 0)
    zr = np.all(x <= 0, axis=-1).mean(axis=1)
    keep = zr < ZERO_T
    x = x[keep] if keep.sum() >= 1 else x[:2]
    # 3. frames that moved since the previous one
    if len(x) >= 2:
        mot = np.linalg.norm(x[1:] - x[:-1], axis=-1).mean(axis=1)
        keep = np.concatenate([[False], mot > MOV_T])
        x = x[keep] if keep.sum() >= 2 else x[:2]
    x = x - 0.5
    return x.reshape(len(x), -1)[:MAX_T].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="short id, used for the folder name")
    ap.add_argument("--name", required=True, help="name shown in the page")
    ap.add_argument("--checkpoint", required=True, help="run folder or checkpoint_best_loss_model_meanw.pth")
    ap.add_argument("--test_hdf5", required=True)
    ap.add_argument("--labels", help="dict_labels_dataset.json (default: next to the checkpoint)")
    ap.add_argument("--n_samples", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--note", default="", help="one line shown under the corpus name")
    ap.add_argument("--aspect", type=float, default=16 / 9, help="width/height of the source video, for drawing only")
    a = ap.parse_args()

    ckpt = a.checkpoint
    if os.path.isdir(ckpt):
        ckpt = glob.glob(f"{ckpt}/**/checkpoint_best_loss_model_meanw.pth", recursive=True)[0]
    run_dir = os.path.dirname(ckpt)
    labels = json.load(open(a.labels or f"{run_dir}/dict_labels_dataset.json"))
    inv = {v: k for k, v in labels.items()}
    ncls = len(labels)
    metrics_path = f"{run_dir}/final_metrics.json"
    paper = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}

    out_site = f"{ROOT}/demo/site"
    out_data = f"{out_site}/data/{a.corpus}"
    os.makedirs(out_data, exist_ok=True)
    os.makedirs(f"{out_site}/models", exist_ok=True)

    # 1. reference through the training code's test pipeline
    args = recipe_args(ncls, a.test_hdf5)
    ds = SignertDataset(a.test_hdf5, transform=None, args=args, device="cpu",
                        dict_labels_dataset=labels, inv_dict_labels_dataset=inv)
    model = load_model(ckpt, ncls)
    ref_logits, ref_lab = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            kp, lab, _, _ = ds[i]
            x = kp.float().flatten(start_dim=1)[:MAX_T].unsqueeze(0)
            ref_logits.append(model(x, None)[0].numpy()); ref_lab.append(int(lab))
    ref_logits, ref_lab = np.stack(ref_logits), np.array(ref_lab)
    ref_top1 = ref_logits.argmax(1)
    acc = (ref_top1 == ref_lab).mean()
    print(f"[ref] PyTorch test accuracy {acc*100:.2f}% on {len(ds)} clips "
          f"(final_metrics.json test_loss_acc: {paper.get('test_loss_acc', float('nan'))*100:.2f}%)")

    # 2. ONNX export, variable T
    onnx_path = f"{out_site}/models/pocketsign_{a.corpus}.onnx"
    torch.onnx.export(DemoWrap(model), torch.randn(1, 60, 192), onnx_path, input_names=["x"],
                      output_names=["logits", "gate"], dynamic_axes={"x": {1: "T"}}, opset_version=17)
    print(f"[onnx] {onnx_path} ({os.path.getsize(onnx_path)/1e6:.2f} MB)")

    # 3. browser preprocessing + ONNX Runtime on every test clip
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    left, right = ds.left_hand_idxs, ds.right_hand_idxs
    raw = [np.transpose(np.array(ds.h5file[k]["data"]), (0, 2, 1)).astype(np.float32) for k in ds.keys]
    diffs, agree = [], 0
    for i, clip in enumerate(raw):
        lg, _ = sess.run(None, {"x": browser_preprocess(clip, left, right)[None]})
        diffs.append(np.abs(lg[0] - ref_logits[i]).max()); agree += int(lg[0].argmax() == ref_top1[i])
    print(f"[check] browser pipeline vs PyTorch: top-1 agrees on {agree}/{len(raw)}, max |logit diff| {max(diffs):.2e}")
    assert agree == len(raw), "browser preprocessing does not reproduce the test pipeline"

    # 4. samples: one clip per class, fixed random subset of classes
    rng = np.random.default_rng(a.seed)
    classes = rng.permutation(sorted(set(ref_lab.tolist())))[:a.n_samples]
    picks = sorted(int(rng.choice(np.where(ref_lab == c)[0])) for c in classes)
    picks.sort(key=lambda i: inv[ref_lab[i]])
    offset, items, blob = 0, [], []
    for i in picks:
        clip = raw[i]
        blob.append(clip.ravel())
        p = np.exp(ref_logits[i] - ref_logits[i].max()); p /= p.sum()
        top5 = np.argsort(-p)[:5]
        items.append({"label": inv[ref_lab[i]], "frames": int(len(clip)), "offset": offset,
                      "ref_top5": [[int(c), round(float(p[c]), 4)] for c in top5]})
        offset += clip.size
    np.concatenate(blob).astype("<f4").tofile(f"{out_data}/clips.bin")
    n_ok = sum(it["ref_top5"][0][0] == labels[it["label"]] for it in items)
    meta = {"corpus": a.corpus, "name": a.name, "note": a.note, "model": f"models/pocketsign_{a.corpus}.onnx",
            "classes": [inv[c] for c in range(ncls)], "n_test": int(len(ds)), "aspect": round(a.aspect, 4),
            "test_top1": round(float(acc) * 100, 2), "left_hand": [int(v) for v in left],
            "right_hand": [int(v) for v in right], "clips": items}
    json.dump(meta, open(f"{out_data}/clips.json", "w"), ensure_ascii=False)
    print(f"[samples] {len(items)} clips ({n_ok} recognised correctly by the model) -> {out_data} "
          f"({os.path.getsize(f'{out_data}/clips.bin')/1e6:.2f} MB)")

    # skeleton for drawing (edges to the synthetic chest point of connections_96.csv, not one of the 96, are skipped)
    import csv
    pts = list(csv.DictReader(open(f"{ROOT}/Data/points_96.csv")))
    name = {int(p["Index"]) - 1: p["Key"] for p in pts}
    edges = [[int(c["origin"]) - 1, int(c["target"]) - 1] for c in csv.DictReader(open(f"{ROOT}/Data/connections_96.csv"))
             if name.get(int(c["origin"]) - 1) == c["origin_name"] and name.get(int(c["target"]) - 1) == c["target_name"]]
    json.dump({"names": [p["Key"] for p in pts], "sections": [p["Section"] for p in pts], "edges": edges},
              open(f"{out_site}/data/skeleton.json", "w"))

    # corpus list read by the page
    idx_path = f"{out_site}/data/corpora.json"
    idx = json.load(open(idx_path)) if os.path.exists(idx_path) else []
    idx = [c for c in idx if c["corpus"] != a.corpus] + [{"corpus": a.corpus, "name": a.name}]
    json.dump(idx, open(idx_path, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
