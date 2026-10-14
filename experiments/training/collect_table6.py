#!/usr/bin/env python
"""Collect the Table 6 ablation runs and emit the LaTeX block.

Reads Results/checkpoints/t6_<dataset>_<variant>/*/*/final_metrics.json and
prints rows in the same format as sec/tables/ablation_model.tex: PI-Top1,
PC-Top1 and TDS^0.10, with the delta against the first row of each branch.
"""
import glob
import json
import os
import sys

PI = "test_loss_Per-Inst Top-1"
PC = "test_loss_Per-Class Top-1"
TDS10 = "test_loss_TDS_th_0.10_ones_over_all"
TDS01 = "test_loss_TDS_th_0.01_ones_over_all"

DATASETS = [("pucp", "PUCP-DGI305"), ("lsa64", "LSA64")]

BRANCHES = [
    (
        "Encoder-Only model (Mean Pooling)",
        [
            ("encoder_only", "Encoder only"),
            ("encoder_only_pos", "+ Sinusoidal Positional Encoding"),
            ("encoder_only_pos_attmap", "+ Keypoint Attention Map"),
        ],
    ),
    (
        "SignERT: (CLS embedding)",
        [
            ("cls_only", "CLS Token only"),
            ("cls_only_pos", "+ Sinusoidal Positional Encoding"),
            ("signert", "+ Keypoint Attention Map (SignERT)"),
        ],
    ),
]


def load(dataset_key, variant):
    pattern = os.path.join(
        "Results", "checkpoints", f"t6_{dataset_key}_{variant}", "*", "*",
        "final_metrics.json",
    )
    hits = sorted(glob.glob(pattern))
    if not hits:
        return None
    # If a run was restarted, take the most recently written file.
    path = max(hits, key=os.path.getmtime)
    with open(path) as f:
        m = json.load(f)
    missing = [k for k in (PI, PC, TDS10) if k not in m]
    if missing:
        print(f"  ! {variant}/{dataset_key}: missing {missing}", file=sys.stderr)
        return None
    # test_metrics.evaluate_flip_batch_masked counts the samples whose
    # prediction is UNCHANGED when the clip is reversed, i.e. the temporal
    # *invariance* rate. The paper's TDS is the complement -- directionality
    # sensitivity -- which is why a model without positional encoding scores
    # 0.00 there while the raw counter reads 100.00.
    return {
        "pi": 100 * m[PI],
        "pc": 100 * m[PC],
        "tds10": 100 - 100 * m[TDS10],
        "tds01": 100 - 100 * m.get(TDS01, float("nan")),
        "path": path,
    }


def cell(value, delta, highlight):
    if delta is None:
        return f"{value:.2f}"
    body = f"{delta:+.2f}"
    if highlight:
        return f"{value:.2f} (\\colorbox{{green!20}}{{\\textbf{{{body}}}}})"
    return f"{value:.2f} ({body})"


def main():
    lines = []
    summary = []
    for ds_key, ds_label in DATASETS:
        lines.append(r"\midrule")
        lines.append(
            r"\multicolumn{4}{c}{\cellcolor{gray!20}\textbf{%s}} \\" % ds_label
        )
        lines.append(r"\midrule")

        for b_i, (branch_label, variants) in enumerate(BRANCHES):
            if b_i > 0:
                lines.append(r"\midrule")
            lines.append(r"\multicolumn{4}{l}{\textbf{%s}} \\" % branch_label)

            rows = [(v, lbl, load(ds_key, v)) for v, lbl in variants]
            if any(r[2] is None for r in rows):
                for v, lbl, r in rows:
                    if r is None:
                        lines.append(f"%% MISSING: {ds_key}/{v}")
                continue

            base = rows[0][2]
            # Which cell gets the green highlight: largest gain in the branch.
            best_pi = max(rows[1:], key=lambda r: r[2]["pi"] - base["pi"])[0]
            best_pc = max(rows[1:], key=lambda r: r[2]["pc"] - base["pc"])[0]
            best_tds = max(rows[1:], key=lambda r: r[2]["tds10"] - base["tds10"])[0]

            for i, (v, lbl, r) in enumerate(rows):
                if i == 0:
                    pi_c = f"{r['pi']:.2f}"
                    pc_c = f"{r['pc']:.2f}"
                    td_c = f"{r['tds10']:.2f}"
                else:
                    pi_c = cell(r["pi"], r["pi"] - base["pi"], v == best_pi)
                    pc_c = cell(r["pc"], r["pc"] - base["pc"], v == best_pc)
                    td_c = cell(r["tds10"], r["tds10"] - base["tds10"], v == best_tds)
                lines.append(
                    f"\\hspace{{1em}}{lbl:<36} & {pi_c} & {pc_c} & {td_c} \\\\"
                )
                summary.append(
                    (ds_label, lbl, r["pi"], r["pc"], r["tds10"], r["tds01"])
                )

    print("\n".join(lines))

    print("\n\n% ---- plain summary ----", file=sys.stderr)
    print(
        "%-14s %-38s %8s %8s %8s %8s"
        % ("dataset", "variant", "PI-Top1", "PC-Top1", "TDS0.10", "TDS0.01"),
        file=sys.stderr,
    )
    for row in summary:
        print("%-14s %-38s %8.2f %8.2f %8.2f %8.2f" % row, file=sys.stderr)


if __name__ == "__main__":
    main()
