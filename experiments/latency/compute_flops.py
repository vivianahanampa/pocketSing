"""Multiply-accumulate counts for every model in the paper.

No FLOP library is installed and torch 1.13 predates torch.utils.flop_counter;
installing ptflops pulls torch 2.8 into the environment, which would shadow the
1.13 the checkpoints were built with. So this counts explicitly, which is
preferable for a paper anyway: the accounting convention is visible rather than
hidden inside a dependency, and Dehghani et al. (ICLR 2022) make exactly the
point that FLOP numbers are incomparable when conventions are not stated.

CONVENTION, stated once:
  * We count MULTIPLY-ACCUMULATES (MACs) and report FLOPs = 2 x MACs.
  * Counted: nn.Linear, convolutions, attention (input projections, the QK^T
    score matmul and the score-value context matmul), and Pose-TGCN's
    GraphConvolution (both of its matmuls: input@weight, then att@support).
  * Not counted: LayerNorm, BatchNorm, dropout, activations, softmax, residual
    adds, and bias adds -- all elementwise or O(n) terms that every convention
    treats as negligible and that no two libraries agree on.
  * Batch 1, one clip. Sequence length matches the latency protocol.

Shapes are read from the live forward pass via hooks rather than derived on
paper, so reshapes inside a model (Pose-TGCN folds [B,T,192] into 96 nodes x 2T
features) are handled correctly instead of being guessed.

    cd final-code
    /home/va0906/.conda/envs/ctcdecode_env4/bin/python paper_assets/compute_flops.py
"""

import os
import sys
import json

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from headtohead import ARCH, GCN_KEYS, build_model, parse_run, stub  # noqa: E402

OUT = os.path.join(ROOT, "paper_final", "paper_signbert", "gen")
KEEP = ["SignERT (ours)", "Encoder+KAM", "CLS-only", "Encoder-only",
        "SILT", "SPOTER", "Pose-TGCN"]


class Counter:
    def __init__(self):
        self.macs = 0
        self.by = {}
        self.handles = []

    def add(self, kind, n):
        self.macs += n
        self.by[kind] = self.by.get(kind, 0) + n

    # -- per-module hooks -------------------------------------------------- #
    def linear(self, m, inp, out):
        # every output element costs in_features MACs
        self.add("linear", out.numel() * m.in_features)

    def conv(self, m, inp, out):
        k = 1
        for d in m.kernel_size:
            k *= d
        self.add("conv", out.numel() * (m.in_channels // m.groups) * k)

    def mha(self, m, inp, out):
        d = m.embed_dim
        q = inp[0]
        k = inp[1] if len(inp) > 1 and torch.is_tensor(inp[1]) else q
        lq, lk = q.numel() // d, k.numel() // d
        # q,k,v input projections AND the output projection. out_proj must be
        # added here, not left to the Linear hook: MultiheadAttention.forward
        # calls F.multi_head_attention_forward with out_proj.weight as a tensor
        # rather than invoking the module, so no hook ever fires for it. Omitting
        # it cost SignERT 6.2 MMACs -- about 19% of its true total.
        self.add("attn_proj", (lq + 2 * lk) * d * d + lq * d * d)
        # QK^T scores and the score-value context product, summed over heads:
        # heads * L_q * L_k * head_dim == L_q * L_k * d for each
        self.add("attn_matmul", 2 * lq * lk * d)

    def gconv(self, m, inp, out):
        x = inp[0]
        n = x.shape[-2]                      # nodes
        b = x.numel() // (n * m.in_features)
        self.add("graph_conv", b * n * m.in_features * m.out_features)  # x @ W
        self.add("graph_conv", b * n * n * m.out_features)              # att @ support

    def attach(self, model):
        for mod in model.modules():
            t = type(mod).__name__
            if isinstance(mod, nn.Linear):
                h = mod.register_forward_hook(self.linear)
            elif isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                h = mod.register_forward_hook(self.conv)
            elif isinstance(mod, nn.MultiheadAttention):
                h = mod.register_forward_hook(self.mha)
            elif t == "GraphConvolution":
                h = mod.register_forward_hook(self.gconv)
            else:
                continue
            self.handles.append(h)

    def detach(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def count(key, num_classes, hp, seq_len):
    model = build_model(key, num_classes, hp)
    gcn = key in GCN_KEYS
    # Transformers must run in train(), NOT eval(). In torch 1.13
    # nn.TransformerEncoderLayer takes a fused "sparsity fast path"
    # (torch._transformer_encoder_layer_fwd) whenever self.training is False,
    # running the layer in one kernel without ever calling MultiheadAttention or
    # its Linears -- forward hooks then see nothing and the model silently counts
    # as ~0 MACs. Dropout is elementwise and adds no MACs, so the count is
    # unaffected. Pose-TGCN stays in eval(): it has no such fast path, and its
    # BatchNorm1d rejects a batch of 1 in training mode.
    model.train() if not gcn else model.eval()
    c = Counter()
    c.attach(model)
    x = torch.randn(1, 50 if gcn else seq_len, 192)
    model(x) if gcn else model(x, None)
    c.detach()

    if not gcn and c.by.get("attn_matmul", 0) == 0:
        raise RuntimeError(
            f"{key}: no attention MACs recorded -- a fused fast path probably "
            f"bypassed the submodules again. Counted: {c.by}")
    return c.macs, c.by


def main():
    stub()
    hh = json.load(open(f"{HERE}/headtohead.json"))
    seq = int(json.load(open(f"{HERE}/bench.json"))["seq_median"])
    name2key = {v: k for k, v in ARCH.items()}

    print(f"seq_len {seq} (Pose-TGCN uses its own 50-frame input), batch 1")
    print("MACs counted explicitly; FLOPs = 2 x MACs\n")
    print(f"  {'model':<18}{'params':>10}{'MMACs':>10}{'GFLOPs':>9}   breakdown")
    res = {}
    for name in KEEP:
        rec = hh["models"][name]
        macs, by = count(name2key[name], 100, parse_run(rec["run"]), seq)
        res[name] = dict(macs=macs, gflops=2 * macs / 1e9, params=rec["params"],
                         breakdown=by)
        top = ", ".join(f"{k} {v/1e6:.1f}M" for k, v in
                        sorted(by.items(), key=lambda kv: -kv[1]))
        print(f"  {name:<18}{rec['params']:>10,}{macs/1e6:>10.1f}"
              f"{2*macs/1e9:>9.3f}   {top}")

    o, r = res["SignERT (ours)"], res["Pose-TGCN"]
    print(f"\n  Pose-TGCN / SignERT MAC ratio: {r['macs']/o['macs']:.1f}x")

    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/flops.json", "w"), indent=1)

    # a macro apiece, so the prose cannot drift from this table
    with open(f"{OUT}/macros_flops.tex", "w") as f:
        f.write("% generated by paper_assets/compute_flops.py -- do not edit\n")
        # same precision as the table, or the prose and the table disagree
        f.write(f"\\newcommand{{\\oursgflops}}{{{o['gflops']:.3f}}}\n")
        f.write(f"\\newcommand{{\\oursmmacs}}{{{o['macs']/1e6:.1f}}}\n")
        f.write(f"\\newcommand{{\\rivalgflops}}{{{r['gflops']:.3f}}}\n")
        f.write(f"\\newcommand{{\\ratioflops}}{{{r['macs']/o['macs']:.1f}}}\n")

    def label(n):
        return "\\textbf{" + n + "}" if n == KEEP[0] else n

    rows = [f"{label(n)} & {res[n]['params']:,} & "
            f"{res[n]['macs']/1e6:.1f} & {res[n]['gflops']:.3f}" for n in KEEP]
    body = " \\\\\n".join(rows)
    open(f"{OUT}/tab_flops.tex", "w").write(
        "\\begin{tabular}{lrrr}\n\\toprule\n"
        "Model & Params & MMACs & GFLOPs \\\\\n\\midrule\n"
        + body + " \\\\\n\\bottomrule\n\\end{tabular}\n")
    print(f"\nwrote {OUT}/flops.json, macros_flops.tex, tab_flops.tex")


if __name__ == "__main__":
    main()
