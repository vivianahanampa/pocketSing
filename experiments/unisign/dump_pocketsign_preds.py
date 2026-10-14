"""Per-clip test predictions of PocketSign checkpoints -> Results/preds/<run>[_last].csv (video, label, pred, hit).
usage: python scripts/dump_pocketsign_preds.py <checkpoint_root> <run> <test.hdf5> [last]
  checkpoint_root: e.g. /home/va0906/SignBer/final-code/Results/checkpoints ; 'last' scores checkpoint_model.pth (final epoch) instead of the min-val-loss one."""
import os, sys, glob, json, csv, numpy as np, torch
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [f"{ROOT}/idea_1", ROOT]; os.chdir(ROOT)
import kam_lib as K
root, run, test = sys.argv[1:4]; last = len(sys.argv) > 4 and sys.argv[4] == "last"
d = glob.glob(f"{root}/{run}/*/*/")[0]; dl = json.load(open(f"{d}/dict_labels_dataset.json")); inv = {v: k for k, v in dl.items()}
art = K.load_articulator_index(); m = K.build_model(len(dl), art.n_features, 4, 3)
m, _ = K.load_checkpoint(m, f"{d}/{'checkpoint_model.pth' if last else 'checkpoint_best_loss_model_meanw.pth'}"); m.eval()
ds, ld = K.load_real_split(test, batch_size=64, label_dicts=(dl, inv)); P, Y = [], []
with torch.no_grad():
    for kp, mask, y, *_ in ld: P += m(kp, mask).argmax(1).tolist(); Y += y.tolist()
names = [v.decode() if isinstance(v, bytes) else v for v in ds.video_name]; os.makedirs("Results/preds", exist_ok=True)
out = f"Results/preds/{run}{'_last' if last else ''}.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["video", "label", "pred", "hit"])
    for n, y, p in zip(names, Y, P): w.writerow([os.path.basename(n), inv[y], inv[p], int(y == p)])
hit = np.array(P) == np.array(Y); print(f"{out}: {hit.sum()}/{len(hit)} = {hit.mean()*100:.2f}")
