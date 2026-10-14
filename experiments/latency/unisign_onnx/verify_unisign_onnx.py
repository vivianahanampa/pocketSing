"""Check the exported Uni-Sign ONNX step against PyTorch (same random input) and save test inputs for the browser.
run: PYTHONPATH=/data/va0906/tmp/pyonnx39 <Uni-Sign python> paper_assets/unisign_onnx/verify_unisign_onnx.py"""
import os, sys, argparse, json, numpy as np, torch, onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
US = "/home/va0906/SignBer/Pocket-sign/unisign"; sys.path.insert(0, US); os.chdir(US)
from models import Uni_Sign
OUT = "/data/va0906/tmp/unisign_onnx"; CKPT = "/home/va0906/SignBer/Pocket-sign/Results/unisign_combined132_2000ep/best_checkpoint.pth"
torch.manual_seed(0); T = 55
x = {"body": torch.randn(1, T, 9, 3), "left": torch.randn(1, T, 21, 3), "right": torch.randn(1, T, 21, 3), "face_all": torch.randn(1, T, 18, 3)}
dec = torch.zeros(1, 1, dtype=torch.long)
m = Uni_Sign(args=argparse.Namespace(dataset="WLASL", hidden_dim=256, label_smoothing=0.2, rgb_support=False))
m.load_state_dict(torch.load(CKPT, map_location="cpu")["model"], strict=True); m = m.float().eval()
import importlib.util; spec = importlib.util.spec_from_file_location("ex", "/home/va0906/SignBer/final-code/paper_assets/unisign_onnx/export_unisign.py")
src = open(spec.origin).read(); cls = src[src.index("class Step"):src.index("T = 55;")]
pre = m.mt5_tokenizer([f"Translate sign language video to {m.lang}: "], return_tensors="pt"); exec(cls)
with torch.no_grad(): ref = Step(m).eval()(x["body"], x["left"], x["right"], x["face_all"], dec).numpy()
so = ort.SessionOptions(); so.intra_op_num_threads = 1
s = ort.InferenceSession(f"{OUT}/unisign_step_ext.onnx", so, providers=["CPUExecutionProvider"])
feeds = {k: v.numpy() for k, v in x.items()}; feeds["decoder_input_ids"] = dec.numpy()
got = s.run(None, feeds)[0]
print("max |onnx - torch| =", float(np.abs(got - ref).max()), "| argmax equal:", int(got.argmax()) == int(ref.argmax()))
for k, v in feeds.items(): v.astype(np.float32 if v.dtype != np.int64 else np.int64).tofile(f"{OUT}/in_{k}.bin")
json.dump({"T": T, "shapes": {k: list(v.shape) for k, v in feeds.items()}, "ref_argmax": int(ref.argmax())}, open(f"{OUT}/inputs.json", "w"))
