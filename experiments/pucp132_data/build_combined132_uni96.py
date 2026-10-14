"""96-keypoint HDF5s of the 132-sign combined Peruvian corpus (same clips/splits as /data/mauricio/combined50),
built from Uni-Sign's RTMPose whole-body pose files exactly as the paper's other 96-point files:
COCO-WholeBody 133 -> points_96.csv order (body by name, chest = shoulder midpoint, hands 91-111 / 112-132, face = 23 + dlib index),
hand points zeroed individually when their score is below THR (fitted against the paper's iconic105-96 file).
Output: Data/combined132_uni96/combined132-96-{Train,Val,Test}.hdf5 (groups: data (T,2,96), label, video_name)."""
import os, re, csv, glob, pickle, h5py, numpy as np, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); FC = "/home/va0906/SignBer/final-code"
rows = list(csv.DictReader(open(f"{FC}/Data/points_96.csv")))
BODY = ["nose","left_eye","right_eye","left_ear","right_ear","left_shoulder","right_shoulder","left_elbow","right_elbow","left_wrist","right_wrist"]
cnt = {}; MAP = []
for r in rows:
    s, k = r["Section"], r["Key"]; j = cnt.get(s, 0); cnt[s] = j + 1
    MAP.append("chest" if k == "chest_middle_up" else BODY.index(k) if s == "pose" else 91 + j if s == "leftHand" else 112 + j if s == "rightHand" else 23 + int(k.split("-")[1]))
HANDS = [j for j, r in enumerate(rows) if r["Section"] in ("leftHand", "rightHand")]
def load_pkl(p):
    d = pickle.load(open(p, "rb"))
    kp = np.stack([np.asarray(x).reshape(-1, 2)[:133] for x in d["keypoints"]]).astype(np.float32)
    sc = np.stack([np.asarray(x).reshape(-1)[:133] for x in d["scores"]]).astype(np.float32); return kp, sc
def to96(kp, sc, thr):
    out = np.zeros((kp.shape[0], 96, 2), np.float32)
    for j, i in enumerate(MAP): out[:, j] = (kp[:, 5] + kp[:, 6]) / 2 if i == "chest" else kp[:, i]
    s96 = np.stack([sc[:, MAP[j]] for j in HANDS], 1); low = s96 < thr
    h = out[:, HANDS]; h[low] = 0; out[:, HANDS] = h; return out
# fit THR on the paper's own iconic105-96 test file (clean signers, equal lengths)
f = h5py.File("/data/cristian/paper_2025/SL_ConnectingPoints/split/iconic105-96-Test.hdf5", "r"); pairs = []
for k in list(f.keys())[:300]:
    b = os.path.splitext(os.path.basename(f[k]["video_name"][()].decode()))[0]
    if b.endswith("_p5"): continue
    pk = glob.glob(f"/data/mauricio/UniSign/pose/*/{b}.pkl")
    if pk:
        kp, sc = load_pkl(pk[0]); a = f[k]["data"][()].transpose(0, 2, 1)
        if len(a) == len(kp): pairs.append((kp, sc, a))
best = None
for thr in np.arange(0.30, 0.71, 0.02):
    ag = np.mean([((to96(kp, sc, thr)[:, HANDS] == 0).all(-1) == (a[:, HANDS] == 0).all(-1)).mean() for kp, sc, a in pairs])
    if best is None or ag > best[1]: best = (round(float(thr), 2), ag)
THR = best[0]; print(f"fitted hand-point threshold {THR}: per-point zero agreement {best[1]:.4f} on {len(pairs)} clips")
# build
U = "/data/mauricio/UniSign"; ic = {}; dg = {}
for p in glob.glob(f"{U}/pose/*/*.pkl"):
    m = re.match(r"s(\d+)_(.+)_p(\d+)\.pkl$", os.path.basename(p))
    if m: ic[(int(m.group(1)), int(m.group(3)))] = p
for p in glob.glob(f"{U}/DGI_pose/*/*.pkl"):
    m = re.match(r"(.+)_\d+_(\d+)\.pkl$", os.path.basename(p))
    if m: dg[int(m.group(2))] = p
dec = lambda d: d.decode() if isinstance(d, bytes) else str(d)
for sp, ours in (("train", "Train"), ("val", "Val"), ("test", "Test")):
    src = h5py.File(f"/data/mauricio/combined50/keypoints_{sp}_combined.h5", "r")
    with h5py.File(f"{ROOT}/Data/combined132_uni96/combined132-96-{ours}.hdf5", "w") as g:
        n = 0
        for k in src:
            v = dec(src[k]["video_name"][()]); lab = dec(src[k]["label"][()])
            if v.endswith("_dgi.npy"): p = dg[int(re.match(r"s\d+_p(\d+)", v).group(1))]
            else: m = re.match(r"s(\d+)_p(\d+)", v); p = ic[(int(m.group(1)), int(m.group(2)))]
            kp, sc = load_pkl(p); a = to96(kp, sc, THR).transpose(0, 2, 1)
            gg = g.create_group(str(n)); gg.create_dataset("data", data=a.astype(np.float64))
            gg.create_dataset("label", data=np.bytes_(lab.encode())); gg.create_dataset("video_name", data=np.bytes_(v.encode())); n += 1
        print(ours, n, "clips")
