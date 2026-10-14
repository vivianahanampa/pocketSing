"""Uni-Sign inputs for the lab's 132-sign combined Peruvian corpus: exactly the clips and splits of
/data/mauricio/combined50/keypoints_{train,val,test}_combined.h5 (the data of paper_132_signal/commands_paper_132_signal).
Iconic clips 's{sign}_p{person}.npy' -> Uni-Sign pose /data/mauricio/UniSign/pose/*/s{sign}_{LABEL}_p{person}.pkl;
DGI clips 's*_p{id}_dgi.npy' -> DGI305 metadata id -> /data/mauricio/UniSign/DGI_pose/*/<gloss>_<n>_<id>.pkl.
Uni-Sign's class token is the 'text' field; we use the Spanish gloss of the combined label so each of the 132 classes has one
unique text and the 6 signs shared by both sources stay one class. Output: Data/unisign_combined132/labels.{train,dev,test}, pose/{ph}/*.pkl"""
import os, re, gzip, glob, pickle, h5py, csv, collections
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Data", "unisign_combined132")
U = "/data/mauricio/UniSign"
ic = {}
for p in glob.glob(f"{U}/pose/*/*.pkl"):
    m = re.match(r"s(\d+)_(.+)_p(\d+)\.pkl$", os.path.basename(p))
    if m: ic[(int(m.group(1)), int(m.group(3)))] = p
dg = {}
for p in glob.glob(f"{U}/DGI_pose/*/*.pkl"):
    m = re.match(r"(.+)_\d+_(\d+)\.pkl$", os.path.basename(p))
    if m: dg[int(m.group(2))] = (p, m.group(1))
meta = {int(r["id"]): r for r in csv.DictReader(open("/data/DGI305AEC_SignERT/DGI305AEC_SignERT_metadata.csv"))}
dec = lambda d: d.decode() if isinstance(d, bytes) else str(d)
for sp, ph in (("train", "train"), ("val", "dev"), ("test", "test")):
    f = h5py.File(f"/data/mauricio/combined50/keypoints_{sp}_combined.h5", "r"); os.makedirs(f"{OUT}/pose/{ph}", exist_ok=True)
    d = {}; miss = []; src = collections.Counter()
    for i, k in enumerate(f):
        v = dec(f[k]["video_name"][()]); lab = dec(f[k]["label"][()])
        if v.endswith("_dgi.npy"):
            pid = int(re.match(r"s\d+_p(\d+)", v).group(1)); hit = dg.get(pid)
            if hit is None or hit[1].lower() != meta[pid]["gloss"].lower() or meta[pid]["gloss"].lower() != lab.lower(): miss.append(v); continue
            path = hit[0]; src["DGI"] += 1
        else:
            m = re.match(r"s(\d+)_p(\d+)", v); path = ic.get((int(m.group(1)), int(m.group(2))))
            if path is None: miss.append(v); continue
            src["Iconic"] += 1
        name = f"{i:05d}"; vid = f"{name}_{os.path.basename(path)[:-4]}.mp4"
        dst = f"{OUT}/pose/{ph}/{vid[:-4]}.pkl"
        if not os.path.lexists(dst): os.symlink(path, dst)
        d[name] = {"name": name, "gloss": "", "text": lab.lower(), "video_path": vid}
    with gzip.open(f"{OUT}/labels.{ph}", "wb") as g: pickle.dump(d, g)
    print(f"{ph}: {len(d)} clips ({dict(src)}), {len({x['text'] for x in d.values()})} classes, unmatched {len(miss)} {miss[:3]}")
