"""Uni-Sign input dirs for LSA64 and PUCP-DGI305-38 from Mauricio's files, in the layout unisign/config.py expects:
<dir>/labels.{train,dev,test} (gzip pickle) and <dir>/pose/{train,dev,test}/<video_path>.pkl. Used for --eval of his checkpoints."""
import os, gzip, pickle
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Data"); U = "/data/mauricio/UniSign"
for name, lab, pose, nested in [("unisign_lsa64", f"{U}/LSA_pose/labels_LSA64_videos", f"{U}/LSA_pose", False), ("unisign_dgi38", f"{U}/DGI_pose/labels_DGI305_videos", f"{U}/DGI_pose", True)]:
    out = f"{ROOT}/{name}"; os.makedirs(f"{out}/pose", exist_ok=True)
    for uni, ph in [("train", "train"), ("val", "dev"), ("test", "test")]:
        d = pickle.load(open(f"{lab}.{uni}", "rb"))
        with gzip.open(f"{out}/labels.{ph}", "wb") as g: pickle.dump(d, g)
        link = f"{out}/pose/{ph}"                      # nested: video_path already starts with 'test/' etc.
        if not os.path.lexists(link): os.symlink(pose if nested else pose, link)
        print(name, ph, len(d), "clips")
