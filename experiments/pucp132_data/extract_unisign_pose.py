"""Uni-Sign's own pose extraction (demo/pose_extraction.py, rtmlib Wholebody, mode 'lightweight', onnxruntime CUDA),
driven over a list of videos so it can be sharded across processes. process_video is imported unchanged.
usage: python extract_unisign_pose.py <list.txt> <tgt_root> <shard> <nshards> [max_workers]
  list.txt lines: <video_path>\t<split>   -> writes <tgt_root>/<split>/<basename>.pkl"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../unisign/demo"))
from pose_extraction import process_video
from rtmlib import Wholebody
lst, root, shard, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
mw = int(sys.argv[5]) if len(sys.argv) > 5 else 16
items = [l.rstrip("\n").split("\t") for l in open(lst) if l.strip()][shard::n]
wb = Wholebody(to_openpose=False, mode="lightweight", backend="onnxruntime", device="cuda")
t0 = time.time()
for i, (v, sp) in enumerate(items):
    os.makedirs(os.path.join(root, sp), exist_ok=True)
    process_video(video_path=v, tgt_dir=os.path.join(root, sp), wholebody=wb, max_workers=mw)
    if i % 100 == 0: print(f"[shard {shard}] {i+1}/{len(items)} {time.time()-t0:.0f}s", flush=True)
print(f"[shard {shard}] DONE {len(items)} videos in {time.time()-t0:.0f}s", flush=True)
