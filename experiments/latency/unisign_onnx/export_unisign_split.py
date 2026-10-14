"""Faithful browser port of Uni-Sign_CSL (Viviana, 2026-10-11: "faithful port first").
(1) encoder.onnx: pose encoder + constant prompt embeddings + mT5 encoder -> encoder hidden states (run once per sign);
(2) mT5 decoder with key/value cache (optimum, merged decoder) -> next-token logits;
(3) the TERMINAR test clip of retime_unisign_v7.py as .bin inputs, plus PyTorch's own 4-beam output ids for checking the JS beam search.
run: PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONPATH=/data/va0906/tmp/pyonnx39 <Uni-Sign python> paper_assets/unisign_onnx/export_unisign_split.py"""
import os, sys, ast, copy, gzip, pickle, argparse, json, numpy as np, torch
US = "/home/va0906/SignBer/Pocket-sign/unisign"; sys.path.insert(0, US); os.chdir(US)
from models import Uni_Sign
OUT = "/data/va0906/tmp/unisign_onnx2"; DATA = "/home/va0906/SignBer/Pocket-sign/Data/unisign_combined132"
CKPT = "/home/va0906/SignBer/Pocket-sign/Results/unisign_combined132_2000ep/best_checkpoint.pth"; SEQ = 55
m = Uni_Sign(args=argparse.Namespace(dataset="WLASL", hidden_dim=256, label_smoothing=0.2, rgb_support=False))
m.load_state_dict(torch.load(CKPT, map_location="cpu")["model"], strict=True); m = m.float().eval()
# real clip, exactly as retime_unisign_v7.py
src = open(f"{US}/datasets.py").read(); ns = {"np": np, "torch": torch, "copy": copy}
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in ("crop_scale", "load_part_kp"): exec(ast.get_source_segment(src, node), ns)
labels = pickle.load(gzip.open(f"{DATA}/labels.test"))
lens = {k: len(pickle.load(open(f"{DATA}/pose/test/{v['video_path'].replace('.mp4', '.pkl')}", "rb"))["scores"]) for k, v in labels.items()}
key = min(lens, key=lambda k: (abs(lens[k] - SEQ), k)); s = labels[key]
pose = pickle.load(open(f"{DATA}/pose/test/{s['video_path'].replace('.mp4', '.pkl')}", "rb"))
idx = np.linspace(0, lens[key] - 1, SEQ).round().astype(int)
kp = ns["load_part_kp"]([pose["keypoints"][i] for i in idx], [pose["scores"][i] for i in idx])
x = {p: kp[p][None].float() for p in kp}
pre = m.mt5_tokenizer([f"Translate sign language video to {m.lang}: "], return_tensors="pt")

class Enc(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
        with torch.no_grad(): self.register_buffer("pre_emb", m.mt5_model.encoder.embed_tokens(pre["input_ids"]).clone())
    def forward(self, body, left, right, face_all):
        m, xx, feats = self.m, {"body": body, "left": left, "right": right, "face_all": face_all}, []
        for part in m.modes:
            g = m.gcn_modules[part](m.proj_linear[part](xx[part]).permute(0, 3, 1, 2))
            if part == "body": bf = g
            elif part == "left": g = g + bf[..., -2][..., None]
            elif part == "right": g = g + bf[..., -1][..., None]
            else: g = g + bf[..., 0][..., None]
            feats.append(m.fusion_gcn_modules[part](g).mean(-1).transpose(1, 2))
        emb = torch.cat([self.pre_emb, m.pose_proj(torch.cat(feats, dim=-1) + m.part_para)], dim=1)
        return m.mt5_model.encoder(inputs_embeds=emb).last_hidden_state
enc = Enc(m).eval()
with torch.no_grad():
    h = enc(x["body"], x["left"], x["right"], x["face_all"])
    ref_ids = m.mt5_model.generate(inputs_embeds=torch.cat([enc.pre_emb, h[:, 0:0]], 1) if False else None, encoder_outputs=None) if False else None
    full = m.mt5_model.generate(encoder_outputs=__import__("transformers").modeling_outputs.BaseModelOutput(last_hidden_state=h),
                                attention_mask=torch.ones(h.shape[:2], dtype=torch.long), max_new_tokens=100, num_beams=4)
torch.onnx.export(enc, (x["body"], x["left"], x["right"], x["face_all"]), f"{OUT}/encoder.onnx", input_names=["body", "left", "right", "face_all"],
                  output_names=["encoder_hidden_states"], opset_version=17)
for k, v in x.items(): v.numpy().astype(np.float32).tofile(f"{OUT}/in_{k}.bin")
np.save(f"{OUT}/ref_enc.npy", h.numpy())
json.dump({"clip": s["video_path"], "frames": lens[key], "label": s["text"], "enc_len": int(h.shape[1]), "ref_ids": full[0].tolist(),
           "ref_text": m.mt5_tokenizer.decode(full[0], skip_special_tokens=True)}, open(f"{OUT}/ref.json", "w"))
print("reference 4-beam ids:", full[0].tolist(), m.mt5_tokenizer.decode(full[0], skip_special_tokens=True), "| enc len", h.shape[1])
# mT5 decoder with cache, via optimum
m.mt5_model.save_pretrained(f"{OUT}/mt5_hf"); m.mt5_tokenizer.save_pretrained(f"{OUT}/mt5_hf")
from optimum.exporters.onnx import main_export
main_export(f"{OUT}/mt5_hf", output=f"{OUT}/dec", task="text2text-generation-with-past", opset=17, device="cpu")
print({f: round(os.path.getsize(f"{OUT}/dec/{f}") / 1e9, 3) for f in sorted(os.listdir(f"{OUT}/dec")) if "onnx" in f})
print("encoder.onnx GB:", round(sum(os.path.getsize(f"{OUT}/{f}") for f in os.listdir(OUT) if f.startswith("encoder")) / 1e9, 3))
