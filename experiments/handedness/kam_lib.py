"""
kam_lib -- library code for the Keypoint Attention Map (KAM) linguistic-reality test.

All imports, data generation, hooks, metrics and statistics live here.
The entry point is main.py.

Background
----------
SignERT has no input embedding layer: raw keypoints are flattened
[B, T, 96, 2] -> [B, T, 192] (data_loader_factory.py:52) and fed straight into
the encoder at d_model = hidden_dim = 192 ("typically 2 x number of keypoints",
parameters.py:88).

Consequently the KAM gate

    mask = importance_predictor(x.mean(dim=1, keepdim=True))   # [B, 1, 192]
    x    = x * mask

is a *per-keypoint-per-coordinate* gate: feature 2*i is keypoint i's x, feature
2*i + 1 is keypoint i's y. Keypoint order is the row order of Data/points_96.csv
(see data_utils.load_keypoints_reference + dataset.get_keypoints_index).

The gate is also computed from the time-averaged input, so it is time-invariant
by construction. Nothing in this file touches frame order.
"""

import os
import sys
import argparse
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# Repo wiring
# --------------------------------------------------------------------------- #

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_POINTS_CSV = os.path.join(REPO_ROOT, "Data", "points_96.csv")

# Region names in the same order dataset.py builds self.region_indices.
REGION_NAMES = ["pose", "left_hand", "right_hand", "face"]


def add_repo_root_to_path():
    """SignERT imports are absolute ('from Src.signert...'), rooted at code-2/."""
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)


def build_model(num_classes, hidden_dim=192, num_heads=4, num_layers=3,
                dim_feedforward=64, dropout=0.3):
    """
    Instantiate the real SignERT so we are testing the actual gate, not a replica.

    num_heads must divide hidden_dim (192 % 4 == 0).
    """
    add_repo_root_to_path()
    from Src.signert.models.signert import SignERT

    return SignERT(
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
    )


# --------------------------------------------------------------------------- #
# Articulator grouping
# --------------------------------------------------------------------------- #

@dataclass
class ArticulatorIndex:
    """Keypoint and flattened-feature indices for each articulator region."""

    keypoint_idx: dict = field(default_factory=dict)   # region -> np.ndarray of keypoint ids
    feature_idx: dict = field(default_factory=dict)    # region -> np.ndarray of feature ids
    n_keypoints: int = 0

    @property
    def n_features(self):
        return 2 * self.n_keypoints


def load_articulator_index(points_csv=DEFAULT_POINTS_CSV):
    """
    Replicate dataset.SignertDataset's region logic exactly.

    dataset.py builds body_part as Section + "_" + Key (data_utils:44) and then:
        left_hand  = startswith("leftHand")  or == "pose_left_wrist"
        right_hand = startswith("rightHand") or == "pose_right_wrist"
        face       = startswith("face")
        pose       = everything else

    Note the two wrist keypoints are assigned to the hands, not to pose. That is
    the repo's convention and we keep it so our numbers line up with theirs.
    """
    df = pd.read_csv(points_csv)
    names = (df["Section"] + "_" + df["Key"]).tolist()

    left, right, face = [], [], []
    for i, name in enumerate(names):
        if name.startswith("leftHand") or name == "pose_left_wrist":
            left.append(i)
        elif name.startswith("rightHand") or name == "pose_right_wrist":
            right.append(i)
        elif name.startswith("face"):
            face.append(i)

    assigned = set(left) | set(right) | set(face)
    pose = [i for i in range(len(names)) if i not in assigned]

    keypoint_idx = {
        "pose": np.array(pose, dtype=int),
        "left_hand": np.array(left, dtype=int),
        "right_hand": np.array(right, dtype=int),
        "face": np.array(face, dtype=int),
    }
    feature_idx = {r: keypoints_to_features(k) for r, k in keypoint_idx.items()}

    return ArticulatorIndex(
        keypoint_idx=keypoint_idx,
        feature_idx=feature_idx,
        n_keypoints=len(names),
    )


def keypoints_to_features(keypoint_ids):
    """Keypoint i occupies flattened features 2i (x) and 2i+1 (y)."""
    keypoint_ids = np.asarray(keypoint_ids, dtype=int)
    return np.stack([2 * keypoint_ids, 2 * keypoint_ids + 1], axis=1).reshape(-1)


# --------------------------------------------------------------------------- #
# Gate capture
# --------------------------------------------------------------------------- #

class KAMRecorder:
    """
    Capture per-sample gate vectors at eval time.

    The model's own _log_keypoint_attention_map is not usable for this study:
    it does a running torch.max with amax(dim=0), which collapses the batch and
    accumulates a single class-agnostic vector across training. We need one gate
    per sample, tagged with its label, so we hook importance_predictor directly.
    """

    def __init__(self, model):
        self.model = model
        self.batches = []
        self._handle = None

    def _hook(self, module, inputs, output):
        # output: [B, 1, n_features] -> [B, n_features]
        self.batches.append(output.detach().squeeze(1).float().cpu())

    def __enter__(self):
        self._handle = self.model.importance_predictor.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return False

    def gates(self):
        if not self.batches:
            return torch.empty(0)
        return torch.cat(self.batches, dim=0)

    def reset(self):
        self.batches = []


@torch.no_grad()
def collect_gates(model, X, y, batch_size=32, device="cpu"):
    """
    Run the model in eval mode over (X, y) and return (gates, labels).

    gates: [N, n_features] float32 in (0, 1)
    """
    model.eval().to(device)
    with KAMRecorder(model) as rec:
        for start in range(0, len(X), batch_size):
            xb = X[start:start + batch_size].to(device)
            model(xb)
        gates = rec.gates()
    return gates.numpy(), y.numpy()


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #

def stub_missing_modules(names=("wandb",)):
    """
    The saved checkpoints pickle objects from Src.signert.training.utils.utils,
    which imports wandb at module level. torch.load therefore needs wandb
    importable even though we never use it. Stubbing avoids installing anything
    into the user's environment.
    """
    import types
    stubbed = []
    for name in names:
        if name in sys.modules:
            continue
        try:
            __import__(name)
        except ImportError:
            mod = types.ModuleType(name)
            mod.__getattr__ = lambda attr: (lambda *a, **k: None)
            sys.modules[name] = mod
            stubbed.append(name)
    return stubbed


def default_args(**overrides):
    """Repo defaults from parameters.get_default_args(), with overrides applied."""
    add_repo_root_to_path()
    from Src.signert.training.utils.parameters import get_default_args

    ns, _ = get_default_args().parse_known_args([])
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


def load_checkpoint(model, ckpt_path, device="cpu"):
    """
    Load a saved SignERT checkpoint, tolerating architecture drift.

    The archived checkpoints contain 'rpe.rel_emb', a relative positional
    encoding that no longer exists anywhere in this codebase (the current
    signert.py uses a parameter-free sinusoidal PositionalEncoding). We
    therefore load non-strictly and report exactly what matched.

    This is safe for gate analysis and ONLY for gate analysis. In forward():

        x = self.apply_keypoint_attention_map(x)   # <- gate computed here
        x = self.apply_positional_encoding(x)      # <- positional encoding after

    The gate is a function of importance_predictor and the input alone, so a
    positional-encoding mismatch cannot change it. Any claim about accuracy or
    intervention deltas DOES need the matching architecture.
    """
    stub_missing_modules()
    add_repo_root_to_path()

    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) \
        if isinstance(ckpt, dict) else ckpt

    # Drop shape-mismatched entries so strict=False can do its job. The only
    # one observed is positional_encoder.pe (max_len 1000 in older checkpoints
    # vs 2000 now). That is a deterministic sinusoidal BUFFER, requires_grad
    # False, and forward() slices pe[:, :x.size(1)] -- with MAX_SEQ_TRAINING=300
    # the two lengths are identical over any sequence we ever see, so keeping
    # the current model's buffer is exactly equivalent.
    model_shapes = {k: v.shape for k, v in model.state_dict().items()}
    mismatched = {
        k: (tuple(v.shape), tuple(model_shapes[k]))
        for k, v in state.items()
        if k in model_shapes and v.shape != model_shapes[k]
    }
    if mismatched:
        state = {k: v for k, v in state.items() if k not in mismatched}

    result = model.load_state_dict(state, strict=False)
    gate_keys = [k for k in state if k.startswith("importance_predictor")]
    gate_missing = [k for k in result.missing_keys if k.startswith("importance_predictor")]

    report = {
        "shape_mismatched": mismatched,
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "top_val_acc": ckpt.get("top_val_acc") if isinstance(ckpt, dict) else None,
        "n_loaded": len(state) - len(result.unexpected_keys),
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
        "gate_keys_in_ckpt": gate_keys,
        "gate_fully_loaded": len(gate_keys) > 0 and not gate_missing,
    }
    return model, report


def load_real_split(hdf5_path, points_csv=DEFAULT_POINTS_CSV, batch_size=32,
                    num_workers=0, device="cpu", label_dicts=None):
    """
    Build a SignertDataset + DataLoader over a preprocessed HDF5 split.

    transform=None is deliberate and important. In dataset.__getsingleitem the
    is_right_dominant region-drop is nested inside `if self.transform:`, so
    passing None disables BOTH the gaussian noise and the region zeroing. The
    gate is then measured on clean, unaugmented input.

    Note this removes the confound from the MEASUREMENT only. The trained
    weights still carry whatever bias the drop induced during training -- that
    needs a separately trained control model, not a loader flag.
    """
    add_repo_root_to_path()
    from torch.utils.data import DataLoader
    from Src.datasets.dataset import SignertDataset
    from Src.datasets.data_loader_factory import DataFactory

    args = default_args(
        batch_size=batch_size,
        num_workers=num_workers,
        path_points=os.path.join(os.path.dirname(points_csv), "connections_96.csv"),
        train_augmentation=0,
        val_augmentation=0,
        test_augmentation=0,
        n_spatial_aug=0,
        n_temporal_aug=0,
        is_right_dominant=0,
    )

    dicts = label_dicts or (None, None)
    dataset = SignertDataset(
        hdf5_path,
        transform=None,                 # no augmentation, no region drop
        landmarks_ref=points_csv,
        dict_labels_dataset=dicts[0],
        inv_dict_labels_dataset=dicts[1],
        device=device,
        path_points=args.path_points,
        args=args,
    )

    factory = DataFactory(args, device=device)
    loader = DataLoader(
        dataset,
        shuffle=False,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=factory.collate_fn,
    )
    return dataset, loader


@torch.no_grad()
def collect_gates_from_loader(model, loader, device="cpu", max_batches=None):
    """
    Capture per-sample gates over a real DataLoader.

    Returns (gates [N, F], labels [N], accuracy). Accuracy is reported but is
    only meaningful when the full architecture matched the checkpoint -- see
    load_checkpoint.
    """
    model.eval().to(device)
    labels, correct, total = [], 0, 0

    with KAMRecorder(model) as rec:
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            keypoints, padding_mask, y, _, _ = batch
            keypoints = keypoints.to(device)
            padding_mask = padding_mask.to(device)

            logits = model(keypoints, padding_mask)
            correct += (logits.argmax(1).cpu() == y.cpu()).sum().item()
            total += len(y)
            labels.append(y.cpu())

        gates = rec.gates().numpy()

    labels = torch.cat(labels).numpy()
    return gates, labels, (correct / total if total else float("nan"))


# --------------------------------------------------------------------------- #
# Synthetic data
# --------------------------------------------------------------------------- #

def make_synthetic_dataset(art, n_classes=6, n_per_class=24, seq_len=16,
                           noise=0.05, signal=0.60, seed=0):
    """
    Tiny dataset with a KNOWN articulator->class mapping.

    Each class is driven by exactly one articulator region: that region's
    keypoints carry a class-specific spatial offset, every other region is pure
    noise. This gives us ground truth to check the metric against -- a working
    detector must recover the driving region.

    Shapes match the real pipeline: [N, T, 2 * n_keypoints], centred near 0
    (dataset.py does `keypoints_instance -= 0.5`).

    Returns (X, y, driving_region) where driving_region[c] is the region name
    that drives class c.
    """
    rng = np.random.default_rng(seed)
    n_features = art.n_features

    driving = [REGION_NAMES[c % len(REGION_NAMES)] for c in range(n_classes)]

    X = rng.normal(0.0, noise, size=(n_classes * n_per_class, seq_len, n_features))
    y = np.repeat(np.arange(n_classes), n_per_class)

    for c in range(n_classes):
        feats = art.feature_idx[driving[c]]
        # A fixed random pattern per class, applied only to its driving region.
        pattern = rng.normal(0.0, 1.0, size=len(feats))
        pattern = signal * pattern / (np.abs(pattern).max() + 1e-8)
        rows = np.where(y == c)[0]
        X[np.ix_(rows, np.arange(seq_len), feats)] += pattern[None, None, :]

    return (
        torch.from_numpy(X).float(),
        torch.from_numpy(y).long(),
        driving,
    )


def planted_gates(art, n_classes=6, n_per_class=24, base=0.5, boost=0.25,
                  noise=0.01, seed=0):
    """
    Synthetic GATE vectors -- not model outputs -- with a known driving region.

    Used to validate the measurement independently of whether the model happens
    to learn a selective gate. If the metric cannot recover a planted signal
    this obvious, the metric is broken and no result on real data means
    anything. Decoupling this from the model matters: "the gate is uniform" and
    "my metric is wrong" produce the same failure otherwise.
    """
    rng = np.random.default_rng(seed)
    driving = [REGION_NAMES[c % len(REGION_NAMES)] for c in range(n_classes)]

    y = np.repeat(np.arange(n_classes), n_per_class)
    g = rng.normal(base, noise, size=(len(y), art.n_features))
    for c in range(n_classes):
        rows = np.where(y == c)[0]
        g[np.ix_(rows, art.feature_idx[driving[c]])] += boost

    return np.clip(g, 0.0, 1.0), y, driving


def train_test_split(X, y, train_frac=0.7, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    cut = int(train_frac * len(X))
    tr, te = idx[:cut], idx[cut:]
    return X[tr], y[tr], X[te], y[te]


# --------------------------------------------------------------------------- #
# Brief training
# --------------------------------------------------------------------------- #

def train_briefly(model, X, y, epochs=30, batch_size=32, lr=1e-3,
                  weight_decay=1e-3, device="cpu", verbose=True, seed=0):
    """Enough optimisation to move the gate off its initialisation. Not a benchmark."""
    torch.manual_seed(seed)
    model.train().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    lossf = nn.CrossEntropyLoss()

    n = len(X)
    history = []
    for epoch in range(epochs):
        perm = torch.randperm(n)
        total, correct, running = 0, 0, 0.0
        for start in range(0, n, batch_size):
            sel = perm[start:start + batch_size]
            xb, yb = X[sel].to(device), y[sel].to(device)

            opt.zero_grad()
            logits = model(xb)
            loss = lossf(logits, yb)
            loss.backward()
            opt.step()

            running += loss.item() * len(sel)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(sel)

        history.append((running / total, correct / total))
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"    epoch {epoch:3d}  loss {running / total:.4f}  acc {correct / total:.3f}")

    return history


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def region_mass(gates, art):
    """
    Fraction of total gate mass per region (sum-based).

    WARNING -- this is confounded by region size. face has 84 of 192 features,
    so it wins on sum alone even when the gate is perfectly uniform. Kept only
    for diagnosis: if region_mass matches the feature-count proportions
    (pose .104 / hands .229 each / face .438) the gate is uniform.
    Use region_intensity for any actual claim.
    """
    mass = np.stack(
        [gates[:, art.feature_idx[r]].sum(axis=1) for r in REGION_NAMES], axis=1
    )
    return mass / (mass.sum(axis=1, keepdims=True) + 1e-12)


def region_intensity(gates, art, normalise=True):
    """
    MEAN gate value per region -- the size-corrected version of region_mass.

    "How hard is each articulator gated, per keypoint" rather than "how much
    total mass does it carry". This is the quantity to use for phonological
    claims: a uniform gate gives equal intensity to every region regardless of
    how many keypoints it has.
    """
    intensity = np.stack(
        [gates[:, art.feature_idx[r]].mean(axis=1) for r in REGION_NAMES], axis=1
    )
    if normalise:
        intensity = intensity / (intensity.sum(axis=1, keepdims=True) + 1e-12)
    return intensity


def gate_stats(gates):
    """Raw dispersion of the gate. If std ~ 0 the gate is uniform and nothing else matters."""
    return {
        "mean": float(gates.mean()),
        "std_across_features": float(gates.std(axis=1).mean()),
        "min": float(gates.min()),
        "max": float(gates.max()),
        "range_within_sample": float((gates.max(axis=1) - gates.min(axis=1)).mean()),
    }


def effect_size(values, labels):
    """
    ABSOLUTE spread of class means, alongside eta^2's relative measure.

    eta^2 is a variance *fraction*: it can read 0.97 while the underlying
    differences are in the fourth decimal place, if within-class variance is
    near zero. Always report both -- eta^2 says "consistent", this says "big".
    """
    cm = class_means(values, labels)
    return {
        "max_minus_min": float((cm.max(axis=0) - cm.min(axis=0)).max()),
        "std_of_class_means": float(cm.std(axis=0).mean()),
    }


def class_means(values, labels):
    """Mean of `values` ([N, D]) within each class -> [C, D]."""
    classes = np.unique(labels)
    return np.stack([values[labels == c].mean(axis=0) for c in classes], axis=0)


def eta_squared(values, labels):
    """
    Between-class variance as a fraction of total variance, averaged over columns.

    This is the effect size for "does the gate depend on which sign it is?".
    0 means the gate is identical across signs; 1 means gate is fully determined
    by the sign. Returned as (mean_over_columns, per_column_array).
    """
    grand = values.mean(axis=0, keepdims=True)
    total_ss = ((values - grand) ** 2).sum(axis=0)

    between_ss = np.zeros(values.shape[1])
    for c in np.unique(labels):
        rows = values[labels == c]
        between_ss += len(rows) * (rows.mean(axis=0) - grand[0]) ** 2

    per_column = between_ss / (total_ss + 1e-12)
    return float(per_column.mean()), per_column


def permutation_test(values, labels, n_perm=200, seed=0):
    """
    Label-shuffle null for eta_squared.

    Returns (observed, null_distribution, p_value). p is the fraction of
    permutations reaching the observed effect, with the standard +1 correction.
    """
    rng = np.random.default_rng(seed)
    observed, _ = eta_squared(values, labels)

    null = np.empty(n_perm)
    shuffled = labels.copy()
    for i in range(n_perm):
        rng.shuffle(shuffled)
        null[i], _ = eta_squared(values, shuffled)

    p = (np.sum(null >= observed) + 1) / (n_perm + 1)
    return observed, null, float(p)


def gate_selectivity(gates):
    """
    How concentrated is the gate across features?

    Returns (normalised_entropy, gini). Low entropy / high gini == selective,
    which is the quantity the "small models are forced to be selective"
    hypothesis predicts should fall as capacity grows.
    """
    p = gates / (gates.sum(axis=1, keepdims=True) + 1e-12)
    ent = -(p * np.log(p + 1e-12)).sum(axis=1)
    norm_ent = ent / np.log(gates.shape[1])

    srt = np.sort(gates, axis=1)
    n = gates.shape[1]
    ranks = np.arange(1, n + 1)[None, :]
    gini = (2 * (ranks * srt).sum(axis=1)) / (n * srt.sum(axis=1) + 1e-12) - (n + 1) / n

    return float(norm_ent.mean()), float(gini.mean())


def recovered_region_accuracy(shares, labels, driving):
    """
    Ground-truth check available only on synthetic data.

    For each class, does the region with the highest mean gate share match the
    region we actually used to generate that class? Returns (accuracy, table).
    """
    cls_shares = class_means(shares, labels)
    hits, table = 0, []
    for c, row in enumerate(cls_shares):
        predicted = REGION_NAMES[int(np.argmax(row))]
        ok = predicted == driving[c]
        hits += ok
        table.append((c, driving[c], predicted, ok, row))
    return hits / len(cls_shares), table


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

def rule(title=""):
    line = "=" * 78
    return f"\n{line}\n{title}\n{line}" if title else line


def format_region_table(table):
    lines = [
        f"  {'class':>5}  {'generated':>11}  {'top gate':>11}  {'ok':>3}   "
        + "  ".join(f"{r:>10}" for r in REGION_NAMES)
    ]
    for c, truth, pred, ok, row in table:
        shares = "  ".join(f"{v:10.3f}" for v in row)
        lines.append(
            f"  {c:>5}  {truth:>11}  {pred:>11}  {'Y' if ok else 'n':>3}   {shares}"
        )
    return "\n".join(lines)


def summarise_null_test(name, observed, null, p):
    return (
        f"  {name}\n"
        f"    observed eta^2      : {observed:.4f}\n"
        f"    permuted null mean  : {null.mean():.4f}  (max {null.max():.4f})\n"
        f"    p-value             : {p:.4f}"
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_argparser():
    p = argparse.ArgumentParser(
        description="Smoke test: does the SignERT keypoint gate vary by sign, "
                    "and does it land on the right articulator?"
    )
    p.add_argument("--n-classes", type=int, default=6)
    p.add_argument("--n-per-class", type=int, default=24)
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--signal", type=float, default=0.60,
                   help="Amplitude of the class-specific pattern in its driving region.")
    p.add_argument("--noise", type=float, default=0.05)
    p.add_argument("--num-heads", type=int, default=4,
                   help="Must divide hidden_dim (2 x n_keypoints).")
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--points-csv", type=str, default=DEFAULT_POINTS_CSV)

    # Real-data mode
    p.add_argument("--real", action="store_true",
                   help="Run Check A on a real HDF5 split with a trained checkpoint "
                        "instead of synthetic data.")
    p.add_argument("--hdf5", type=str, default=None,
                   help="Path to a preprocessed *-Test.hdf5 split.")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Path to checkpoint_best_model.pth.")
    p.add_argument("--max-batches", type=int, default=None,
                   help="Cap batches for a fast pass. None = whole split.")
    p.add_argument("--num-workers", type=int, default=0,
                   help="Keep 0: h5py handles do not survive forked workers cleanly.")
    p.add_argument("--top-classes", type=int, default=12,
                   help="How many classes to show in the per-sign region table.")
    return p
