"""
Smoke test for Direction 1 -- is the keypoint attention linguistically real?

Runs the two cheapest decisive checks before committing to the direction:

  Check A (the null test)
      Does the per-sample gate vary by sign at all? If the gate is essentially
      the same vector for every sign, there is nothing to map onto phonology and
      the whole direction is dead. This is the fastest kill-shot, so it runs first.

  Check B (recovery)
      On synthetic data where we KNOW which articulator drives each class, does
      the highest-gate region match the driving region? This validates that the
      measurement can detect real structure when structure exists -- if it fails
      here, a null result on real data would be uninterpretable.

The untrained model is the control condition, and it matters. The gate is a
deterministic function of the (class-dependent) input even at initialisation, so
eta^2 > 0 before any training. The meaningful signal is trained-vs-untrained,
NOT trained-vs-zero. Reporting only a permutation p-value would overstate the
result -- this is the same trap Hewitt & Liang's control tasks exist to catch.

Synthetic data only. Nothing here touches frame order, so the temporal firewall
holds trivially.

    python idea_1/main.py
    python idea_1/main.py --n-classes 8 --epochs 60 --device cuda
"""

import numpy as np
import torch

import kam_lib as K


def run_real(args):
    """
    Check A on real data: does the gate of a TRAINED model vary by sign?

    This is the experiment the synthetic run cannot settle. There, the task
    saturated (loss 0.0 by epoch 10), so the gate froze near initialisation for
    most of training. A real checkpoint has had sustained gradient over a hard
    100-class problem.
    """
    import json
    import os

    print(K.rule("REAL DATA -- Check A"))
    art = K.load_articulator_index(args.points_csv)

    ckpt_dir = os.path.dirname(args.checkpoint)
    labels_json = os.path.join(ckpt_dir, "dict_labels_dataset.json")
    label_dicts = None
    num_classes = args.n_classes
    if os.path.exists(labels_json):
        d = json.load(open(labels_json))
        inv = {v: k for k, v in d.items()}
        label_dicts = (d, inv)
        num_classes = len(d)
        print(f"  label map      : {labels_json} ({num_classes} classes)")
    else:
        print(f"  label map      : NOT FOUND, falling back to --n-classes={num_classes}")

    print(f"  split          : {args.hdf5}")
    print(f"  checkpoint     : {args.checkpoint}")

    # ------------------------------------------------------------ checkpoint
    model = K.build_model(
        num_classes=num_classes,
        hidden_dim=art.n_features,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
    )
    model, rep = K.load_checkpoint(model, args.checkpoint, device=args.device)

    print(f"\n  loaded tensors : {rep['n_loaded']}")
    print(f"  epoch          : {rep['epoch']}   top_val_acc: {rep['top_val_acc']}")
    if rep["unexpected_keys"]:
        print(f"  UNEXPECTED     : {rep['unexpected_keys']}")
        print("                   (architecture drift -- see load_checkpoint docstring)")
    if rep["missing_keys"]:
        print(f"  MISSING        : {rep['missing_keys']}")
    print(f"  gate weights fully loaded : {rep['gate_fully_loaded']}")
    if not rep["gate_fully_loaded"]:
        print("\n  Gate weights did not load. The measurement would be meaningless. Stop.")
        return

    # ----------------------------------------------------------------- data
    _, loader = K.load_real_split(
        args.hdf5,
        points_csv=args.points_csv,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        label_dicts=label_dicts,
    )

    gates, labels, acc = K.collect_gates_from_loader(
        model, loader, device=args.device, max_batches=args.max_batches
    )
    print(f"\n  gates captured : {gates.shape} over {len(np.unique(labels))} classes")
    print(f"  model accuracy : {acc:.4f}"
          + ("   (UNRELIABLE -- architecture drift)" if rep["unexpected_keys"] else ""))

    # -------------------------------------------------------------- control
    ctrl = K.build_model(num_classes, art.n_features, args.num_heads, args.num_layers)
    gc, lc, _ = K.collect_gates_from_loader(
        ctrl, loader, device=args.device, max_batches=args.max_batches
    )

    # -------------------------------------------------------------- measure
    s1, s0 = K.region_intensity(gates, art), K.region_intensity(gc, art)
    obs1, null1, p1 = K.permutation_test(s1, labels, args.n_perm, args.seed)
    obs0, _, _ = K.permutation_test(s0, lc, args.n_perm, args.seed)
    es1, es0 = K.effect_size(s1, labels), K.effect_size(s0, lc)
    ent1, gini1 = K.gate_selectivity(gates)
    ent0, gini0 = K.gate_selectivity(gc)
    st1, st0 = K.gate_stats(gates), K.gate_stats(gc)

    print(K.rule("RESULT"))
    print(f"  {'':22} {'untrained':>12} {'TRAINED':>12}")
    for name, a, b in [
        ("region eta^2", obs0, obs1),
        ("effect size (max-min)", es0["max_minus_min"], es1["max_minus_min"]),
        ("gini (0=uniform)", gini0, gini1),
        ("entropy (1=uniform)", ent0, ent1),
        ("gate std across feats", st0["std_across_features"], st1["std_across_features"]),
        ("gate range in sample", st0["range_within_sample"], st1["range_within_sample"]),
    ]:
        print(f"  {name:<22} {a:>12.5f} {b:>12.5f}")
    print(f"\n  permutation p (trained): {p1:.4f}  (null mean {null1.mean():.4f})")

    cm = K.class_means(s1, labels)
    print(f"\n  mean region intensity, first {min(args.top_classes, len(cm))} classes:")
    print("    " + "  ".join(f"{r:>11}" for r in K.REGION_NAMES))
    for c in range(min(args.top_classes, len(cm))):
        print("    " + "  ".join(f"{v:11.4f}" for v in cm[c]))

    print(K.rule("VERDICT"))
    uniform = gini1 < 0.05
    moved = es1["max_minus_min"] > 2 * es0["max_minus_min"]
    print(f"  gate near-uniform (gini<0.05)     : {'YES' if uniform else 'no'}")
    print(f"  effect >2x untrained control      : {'YES' if moved else 'no'}")
    print(f"  varies by sign (p<0.05)           : {'YES' if p1 < 0.05 else 'no'}")

    if uniform:
        print("\n  Gate is flat on real data too. The phonology question cannot be")
        print("  asked of this gate as trained -- there is no selectivity to map.")
        print("  Add an L1/entropy penalty on the gate and retrain, or pivot the")
        print("  paper to why an unregularised gate stays uniform.")
    elif moved and p1 < 0.05:
        print("\n  Gate is non-degenerate and sign-dependent. Proceed to the ASL-LEX")
        print("  mapping, then the intervention arm.")
    else:
        print("\n  Weak or ambiguous. Read the numbers above before proceeding.")


def main():
    args = K.build_argparser().parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.real:
        if not args.hdf5 or not args.checkpoint:
            raise SystemExit("--real requires both --hdf5 and --checkpoint")
        return run_real(args)

    # ----------------------------------------------------------------- setup
    print(K.rule("SETUP"))
    art = K.load_articulator_index(args.points_csv)
    print(f"  points file    : {args.points_csv}")
    print(f"  keypoints      : {art.n_keypoints}")
    print(f"  gate features  : {art.n_features}  (= hidden_dim, 2 per keypoint)")
    for r in K.REGION_NAMES:
        print(f"    {r:<11} {len(art.keypoint_idx[r]):>3} keypoints "
              f"-> {len(art.feature_idx[r]):>3} features")

    X, y, driving = K.make_synthetic_dataset(
        art,
        n_classes=args.n_classes,
        n_per_class=args.n_per_class,
        seq_len=args.seq_len,
        noise=args.noise,
        signal=args.signal,
        seed=args.seed,
    )
    Xtr, ytr, Xte, yte = K.train_test_split(X, y, seed=args.seed)
    print(f"\n  synthetic data : {tuple(X.shape)}  "
          f"({args.n_classes} classes x {args.n_per_class})")
    print(f"  train / test   : {len(Xtr)} / {len(Xte)}")
    print("  driving region per class:")
    for c, r in enumerate(driving):
        print(f"    class {c} <- {r}")

    model = K.build_model(
        num_classes=args.n_classes,
        hidden_dim=art.n_features,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  model          : SignERT, {n_params:,} params, "
          f"hidden_dim={art.n_features}, heads={args.num_heads}, "
          f"layers={args.num_layers}")

    # ------------------------------------- Check 0: is the MEASUREMENT correct?
    print(K.rule("CHECK 0 -- metric validation on planted gates (no model)"))
    gp, lp, dp = K.planted_gates(art, args.n_classes, args.n_per_class, seed=args.seed)
    ip = K.region_intensity(gp, art)
    acc_p, table_p = K.recovered_region_accuracy(ip, lp, dp)
    mass_p = K.region_mass(gp, art)
    acc_pm, _ = K.recovered_region_accuracy(mass_p, lp, dp)

    print(f"  planted gates       : {gp.shape}, driving region boosted by +0.25")
    print(f"  recovery, intensity : {acc_p:.3f}   <- size-corrected (mean per region)")
    print(f"  recovery, mass      : {acc_pm:.3f}   <- sum-based, size-confounded")
    if acc_p < 1.0:
        print("\n  METRIC IS BROKEN. It cannot recover a planted signal. Stop here.")
        return

    # ------------------------------------------------- control: untrained gate
    print(K.rule("CONTROL -- untrained model"))
    g0, l0 = K.collect_gates(model, Xte, yte, args.batch_size, args.device)
    s0 = K.region_intensity(g0, art)
    obs0, null0, p0 = K.permutation_test(s0, l0, args.n_perm, args.seed)
    ent0, gini0 = K.gate_selectivity(g0)
    st0 = K.gate_stats(g0)
    es0 = K.effect_size(s0, l0)

    print(f"  gates captured : {g0.shape}")
    print(K.summarise_null_test("region-intensity eta^2 (untrained)", obs0, null0, p0))
    print(f"    effect size         : max-min across class means "
          f"{es0['max_minus_min']:.5f}")
    print(f"    selectivity         : entropy {ent0:.4f}  gini {gini0:.4f}")
    print(f"    gate values         : mean {st0['mean']:.4f}  "
          f"std-across-features {st0['std_across_features']:.4f}  "
          f"range {st0['range_within_sample']:.4f}")
    print("\n  This is the floor. A random gate is still input-dependent, and the")
    print("  inputs are class-dependent, so eta^2 here is > 0 by construction.")

    # ------------------------------------------------------------- training
    print(K.rule("TRAINING (brief -- not a benchmark)"))
    K.train_briefly(
        model, Xtr, ytr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
    )

    # ------------------------------------------------- Check A: the null test
    print(K.rule("CHECK A -- does the gate vary by sign?"))
    g1, l1 = K.collect_gates(model, Xte, yte, args.batch_size, args.device)
    s1 = K.region_intensity(g1, art)
    obs1, null1, p1 = K.permutation_test(s1, l1, args.n_perm, args.seed)
    ent1, gini1 = K.gate_selectivity(g1)
    st1 = K.gate_stats(g1)
    es1 = K.effect_size(s1, l1)

    print(K.summarise_null_test("region-intensity eta^2 (trained)", obs1, null1, p1))
    print(f"    effect size         : max-min across class means "
          f"{es1['max_minus_min']:.5f}  (untrained {es0['max_minus_min']:.5f})")
    print(f"    selectivity         : entropy {ent1:.4f}  gini {gini1:.4f}")
    print(f"    gate values         : mean {st1['mean']:.4f}  "
          f"std-across-features {st1['std_across_features']:.4f}  "
          f"range {st1['range_within_sample']:.4f}")

    obs1f, _ = K.eta_squared(g1, l1)
    obs0f, _ = K.eta_squared(g0, l0)
    print(f"\n  per-feature eta^2   : untrained {obs0f:.4f} -> trained {obs1f:.4f}")
    print(f"  per-region  eta^2   : untrained {obs0:.4f} -> trained {obs1:.4f}")

    lift = obs1 - obs0
    print(f"  lift over control   : {lift:+.4f}")

    # -------------------------------------------------- Check B: recovery
    print(K.rule("CHECK B -- does the gate land on the driving articulator?"))
    acc, table = K.recovered_region_accuracy(s1, l1, driving)
    print(K.format_region_table(table))
    print(f"\n  recovery accuracy   : {acc:.3f}  ({int(acc * len(table))}/{len(table)} classes)")

    acc0, _ = K.recovered_region_accuracy(s0, l0, driving)
    print(f"  untrained control   : {acc0:.3f}")
    print(f"  chance              : {1 / len(K.REGION_NAMES):.3f}")

    # ------------------------------------------------------------- verdict
    print(K.rule("VERDICT"))
    UNIFORM_GINI = 0.05
    metric_ok = acc_p == 1.0
    signal = p1 < 0.05 and lift > 0
    recovered = acc > acc0 and acc > 1 / len(K.REGION_NAMES)
    uniform = gini1 < UNIFORM_GINI

    print(f"  metric recovers planted signal     : {'YES' if metric_ok else 'NO'}")
    print(f"  gate varies by sign beyond control : {'YES' if signal else 'NO'}")
    print(f"  gate recovers driving articulator  : {'YES' if recovered else 'NO'}")
    print(f"  gate is near-uniform (gini<{UNIFORM_GINI})    : "
          f"{'YES' if uniform else 'no'}")

    if uniform:
        print("\n  The gate is essentially flat -- it assigns near-identical weight to")
        print("  every keypoint. Nothing forces it not to: grep the training path and")
        print("  the only entropy_loss is on LOGITS (train_util.py:30), while every")
        print("  reference to keypoint_attention_map (train.py:368-396, test_util.py)")
        print("  is visualisation. There is no sparsity or selectivity term on the")
        print("  gate anywhere, and the classifier can ignore irrelevant dimensions")
        print("  downstream, so no gradient pushes the gate to specialise.")
        print("\n  This is the finding, not a bug. Before the phonology question can")
        print("  even be asked, the gate has to be non-degenerate. Options: add an L1")
        print("  or entropy penalty on the gate and re-test, or reframe the paper")
        print("  around WHY an unregularised gate stays flat.")
    elif metric_ok and signal and recovered:
        print("\n  Plumbing works and the metric has power. Swap the synthetic")
        print("  generator for a WLASL100 loader and re-run Check A.")
    else:
        print("\n  Mixed result -- read the per-check numbers above before proceeding.")

    print("\n  Reminders before this touches real data:")
    print("    1. is_right_dominant=1 zeroes a whole region on ~50% of samples,")
    print("       left hand 50% / pose 25% / face 25% / right hand NEVER")
    print("       (dataset.py + augmentations_spatial.py:321). That biases exactly")
    print("       the articulators this study measures. Train a drop-disabled")
    print("       control -- and note that flipping is_right_dominant also enables")
    print("       horizontal flip, so the two flags need separating first.")
    print("    2. Correlation is not necessity. The strong claim needs the")
    print("       intervention arm: zero the gate on expected vs unexpected")
    print("       articulators and measure the accuracy delta.")
    print()


if __name__ == "__main__":
    main()
