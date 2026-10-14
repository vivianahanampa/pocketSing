"""Export Uni-Sign_CSL (PUCP-132 fine-tune, pose only) to ONNX for the browser timing (Viviana, 2026-10-11: "try to run it").
One graph = one decoding step of Uni-Sign's own inference: pose encoder + prompt -> mT5 encoder -> mT5 decoder -> next-token logits.
Weights are 2.3 GB in fp32, above protobuf's 2 GB limit, so they go to an external data file. Output: /data/va0906/tmp/unisign_onnx/
run: /data/mauricio/conda/.conda/envs/Uni-Sign/bin/python paper_assets/unisign_onnx/export_unisign.py"""
import os, sys, argparse, json, numpy as np, torch
US = "/home/va0906/SignBer/Pocket-sign/unisign"; sys.path.insert(0, US); os.chdir(US)
from models import Uni_Sign
OUT = "/data/va0906/tmp/unisign_onnx"; CKPT = "/home/va0906/SignBer/Pocket-sign/Results/unisign_combined132_2000ep/best_checkpoint.pth"
m = Uni_Sign(args=argparse.Namespace(dataset="WLASL", hidden_dim=256, label_smoothing=0.2, rgb_support=False))
m.load_state_dict(torch.load(CKPT, map_location="cpu")["model"], strict=True); m = m.float().eval()
pre = m.mt5_tokenizer([f"Translate sign language video to {m.lang}: "], return_tensors="pt")

class Step(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
        self.register_buffer("pre_ids", pre["input_ids"]); self.register_buffer("pre_mask", pre["attention_mask"])
    def forward(self, body, left, right, face_all, decoder_input_ids):
        m, x, feats = self.m, {"body": body, "left": left, "right": right, "face_all": face_all}, []
        for part in m.modes:
            g = m.gcn_modules[part](m.proj_linear[part](x[part]).permute(0, 3, 1, 2))
            if part == "body": bf = g
            elif part == "left": g = g + bf[..., -2][..., None]
            elif part == "right": g = g + bf[..., -1][..., None]
            else: g = g + bf[..., 0][..., None]
            feats.append(m.fusion_gcn_modules[part](g).mean(-1).transpose(1, 2))
        emb = m.pose_proj(torch.cat(feats, dim=-1) + m.part_para)
        B = emb.shape[0]; ids = self.pre_ids.expand(B, -1)
        emb = torch.cat([m.mt5_model.encoder.embed_tokens(ids), emb], dim=1)
        mask = torch.cat([self.pre_mask.expand(B, -1), torch.ones(B, body.shape[1], dtype=self.pre_mask.dtype)], dim=1)
        enc = m.mt5_model.encoder(inputs_embeds=emb, attention_mask=mask).last_hidden_state
        return m.mt5_model(encoder_outputs=(enc,), attention_mask=mask, decoder_input_ids=decoder_input_ids).logits[:, -1]

T = 55; ex = (torch.randn(1, T, 9, 3), torch.randn(1, T, 21, 3), torch.randn(1, T, 21, 3), torch.randn(1, T, 18, 3), torch.zeros(1, 1, dtype=torch.long))
step = Step(m).eval()
with torch.no_grad(): ref = step(*ex)
path = f"{OUT}/unisign_step.onnx"
torch.onnx.export(step, ex, path, input_names=["body", "left", "right", "face_all", "decoder_input_ids"], output_names=["logits"],
                  dynamic_axes={"body": {0: "B"}, "left": {0: "B"}, "right": {0: "B"}, "face_all": {0: "B"}, "decoder_input_ids": {0: "B", 1: "L"}, "logits": {0: "B"}},
                  opset_version=17)
import onnx; mp = onnx.load(path, load_external_data=False)
onnx.save_model(onnx.load(path), f"{OUT}/unisign_step_ext.onnx", save_as_external_data=True, all_tensors_to_one_file=True, location="unisign_step_ext.onnx.data", size_threshold=1024)
np.save(f"{OUT}/ref_logits.npy", ref.numpy()); [np.save(f"{OUT}/in_{n}.npy", t.numpy()) for n, t in zip(["body", "left", "right", "face_all", "dec"], ex)]
print("exported:", {f: round(os.path.getsize(f"{OUT}/{f}") / 1e9, 3) for f in os.listdir(OUT) if f.startswith("unisign_step")}, "GB")
