"""Python twin of the browser port (same ONNX files, ONNX Runtime 1.19.2 CPU): checks the beam search reproduces PyTorch's output."""
import json, numpy as np, onnxruntime as ort
D = "/data/va0906/tmp/unisign_onnx2"; NB, EOS, START, MAXLEN = 4, 1, 0, 101
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.add_session_config_entry("session.disable_prepacking", "1")
enc = ort.InferenceSession(f"{D}/encoder.onnx", so, providers=["CPUExecutionProvider"])
dec = ort.InferenceSession(f"{D}/dec/decoder_ext.onnx", so, providers=["CPUExecutionProvider"])
sh = {"body": (1, 55, 9, 3), "left": (1, 55, 21, 3), "right": (1, 55, 21, 3), "face_all": (1, 55, 18, 3)}
x = {k: np.fromfile(f"{D}/in_{k}.bin", dtype=np.float32).reshape(s) for k, s in sh.items()}
h = enc.run(None, x)[0]; print("encoder diff vs torch:", float(np.abs(h - np.load(f"{D}/ref_enc.npy")).max()))
hs = np.repeat(h, NB, 0); Le = h.shape[1]; mask = np.ones((NB, Le), np.int64)
names = [i.name for i in dec.get_inputs()]; onames = [o.name for o in dec.get_outputs()]
seqs = [[START] for _ in range(NB)]; bscore = np.array([0, -1e9, -1e9, -1e9], np.float32); past = None; hyps = []; worst = 1e9; done = False; steps = 0
def add(tok, s, gl):
    global worst
    sc = s / gl
    if len(hyps) < NB or sc > worst:
        hyps.append((sc, tok))
        if len(hyps) > NB:
            o = sorted((v[0], i) for i, v in enumerate(hyps)); del hyps[o[0][1]]; worst = o[1][0]
        else: worst = min(sc, worst)
while True:
    f = {"encoder_attention_mask": mask, "encoder_hidden_states": hs, "input_ids": np.array([[s[-1]] for s in seqs], np.int64),
         "use_cache_branch": np.array([past is not None])}
    for n in names:
        if n.startswith("past_key_values"):
            f[n] = past[n.replace("past_key_values", "present")] if past else np.zeros((NB, 12, 0, 64), np.float32)
    out = dict(zip(onames, dec.run(None, f))); steps += 1
    lg = out["logits"][:, -1].astype(np.float64); lp = lg - (lg.max(1, keepdims=True) + np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1, keepdims=True)))
    sc = (lp + bscore[:, None]).reshape(-1); V = lg.shape[1]; top = np.argsort(-sc)[:2 * NB]
    cur = len(seqs[0]) + 1; nb = []
    for r, fi in enumerate(top):
        bi, tok = divmod(int(fi), V)
        if tok == EOS:
            if r >= NB: continue
            add(seqs[bi][:], float(sc[fi]), cur - 1)
        else: nb.append((float(sc[fi]), tok, bi))
        if len(nb) == NB: break
    done = done or (len(hyps) >= NB and worst >= float(sc[top[0]]) / (cur - 1))
    idx = [b for _, _, b in nb]; seqs = [seqs[b] + [t] for _, t, b in nb]; bscore = np.array([s for s, _, _ in nb], np.float32)
    newp = {k: v[idx] for k, v in out.items() if k.startswith("present") and ".decoder." in k}
    if past is None: newp.update({k: v for k, v in out.items() if k.startswith("present") and ".encoder." in k})  # cross-attention cache: from step 1, same for all beams
    else: newp.update({k: v for k, v in past.items() if ".encoder." in k})
    past = newp
    if done or len(seqs[0]) >= MAXLEN: break
if not done:
    for b in range(NB): add(seqs[b], float(bscore[b]), len(seqs[b]) - 1)
best = max(hyps, key=lambda t: t[0])[1]; ids = best + [EOS] if len(best) < MAXLEN else best
ref = json.load(open(f"{D}/ref.json"))["ref_ids"]; print("ids", ids, "| torch", ref, "| match:", ids == ref, "| decoder steps", steps)
