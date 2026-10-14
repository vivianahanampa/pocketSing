"""
Convert Uni-Sign's pose pickles into the HDF5 format this pipeline reads, so
PocketSign can be trained on the *same* keypoints Uni-Sign consumed.

Uni-Sign pkl : {"keypoints": [T,1,133,2], "scores": [T,1,133]}, coords already
               in roughly [0,1] -- the same space as the 96-keypoint HDF5.
Output       : one group per clip with data [T,2,133], label, video_name,
               matching Src/datasets/dataset.py __getsingleitem.

Confidence scores are dropped: PocketSign has no channel for them, and keeping
the comparison to coordinates-only is the point.
"""
import argparse, pickle, glob, os
import numpy as np
import h5py


def load_clip(path):
    d = pickle.load(open(path, "rb"))
    kp = np.asarray(d["keypoints"], dtype=np.float64)   # [T,1,133,2]
    if kp.ndim == 4:
        kp = kp[:, 0]                                   # [T,133,2]
    return np.transpose(kp, (0, 2, 1))                  # [T,2,133]


def write(out_path, items):
    with h5py.File(out_path, "w") as f:
        for i, (arr, gloss, name) in enumerate(items):
            g = f.create_group(str(i))
            g.create_dataset("data", data=arr)
            g.create_dataset("label", data=gloss.encode("utf-8"))
            g.create_dataset("video_name", data=name.encode("utf-8"))
    print("  wrote %-46s %4d clips  %d glosses" % (
        os.path.basename(out_path), len(items), len({g for _, g, _ in items})))


def do_lsa64(src, out_prefix):
    # filename NNN_SSS_RRR.pkl = sign_signer_repetition; signer-independent split
    splits = {"Train": [], "Val": [], "Test": []}
    for p in sorted(glob.glob(os.path.join(src, "*.pkl"))):
        sign, signer, _ = os.path.basename(p)[:-4].split("_")
        part = "Train" if int(signer) <= 8 else ("Val" if int(signer) == 9 else "Test")
        splits[part].append((load_clip(p), sign, os.path.basename(p)[:-4]))
    for part, items in splits.items():
        write("%s-%s.hdf5" % (out_prefix, part), items)


def do_dgi(src, out_prefix):
    # already split into train/val/test dirs; gloss is the filename minus _N_N
    for part, sub in [("Train", "train"), ("Val", "val"), ("Test", "test")]:
        items = []
        for p in sorted(glob.glob(os.path.join(src, sub, "*.pkl"))):
            stem = os.path.basename(p)[:-4]
            gloss = stem.rsplit("_", 2)[0]
            items.append((load_clip(p), gloss, stem))
        write("%s-%s.hdf5" % (out_prefix, part), items)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["lsa64", "dgi"], required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out_prefix", required=True)
    a = ap.parse_args()
    (do_lsa64 if a.which == "lsa64" else do_dgi)(a.src, a.out_prefix)
