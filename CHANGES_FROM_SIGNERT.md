# What changed from the original SignERT code

This repository is the lab's SignERT codebase (first commit, 4 August 2026) with the changes made for the PocketSign paper.
**PocketSign is the model the code calls `signert`** (`--model_name=signert`); the name was not changed in the code so old
checkpoints and scripts keep working.

All changes are switchable. With the defaults, the model architecture and parameter count are unchanged
(615,076 parameters for 100 signs). The only change that is *on by default* is the padding fix (1 below); `--legacy_pad_pooling=1` turns it off.

## Summary

| # | Change | Files | Flag | Default | Used in the paper |
|---|---|---|---|---|---|
| 1 | Padding fix: gate and mean-pooling ignore padded frames | `models/others/utils/pooling.py` (new), `models/signert.py`, `models/others/encoder_only*.py`, `loaders/load_model.py` | `--legacy_pad_pooling` | 0 (fix on) | yes, every run |
| 2 | All-padding clips no longer produce NaN | `datasets/data_loader_factory.py` | none | always on | yes |
| 3 | Length bucketing of training batches | `datasets/length_bucket_sampler.py` (new), `data_loader_factory.py`, `dataset.py` | `--bucket_by_length`, `--bucket_pool_batches` | 0 (off) | yes, PocketSign runs (`=1`); baselines off |
| 4 | Region-drop switch really removes region drop | `augmentations/augmentations_torch.py`, `dataset.py` | `--use_region_drop` | 1 (on) | ablation only |
| 5 | Flip-only ablation keeps other augmentations' rates | `augmentations_torch.py`, `dataset.py`, `parameters.py` | `--use_flip` | 1 | ablation only |
| 6 | Shared-vector ("static") gate as a control | `models/signert.py`, `loaders/load_model.py`, `parameters.py` | `--gate_mode` | `mlp` (paper's gate) | Section 5.4.1 control |
| 7 | Selectable keypoint set | `dataset.py`, `augmentations_spatial.py`, `parameters.py` | `--landmarks_ref`, `--connections_ref` | 96-keypoint files | no (96 keypoints everywhere) |
| 8 | Results saved without W&B | `train.py` | none | always on | yes |
| 9 | Temporal-direction metric also at threshold 0.1 | `training/test_metrics.py` | none | always on | no |

`Src/` paths are relative to `Src/signert/` or `Src/datasets/`. Everything else in `Src/` is the original code.

## Details

### 1. Padding fix (the important one)

**Before:** clips in a batch are padded with zeros to the longest clip. The keypoint gate reads the clip's *average pose*,
and the mean-pooling models average the encoder outputs, both over the padded length. Padding is not neutral here:
the dataset subtracts 0.5 from every coordinate first, so a padded frame looks like a pose at the body centre.
The result was that **the same clip got different gate values and predictions depending on which clips shared its batch**:
up to 0.43 drift in gate values and 1.87 points of top-1 spread from batch order alone.

**Now:** `masked_mean()` averages only the real frames, using the `padding_mask` the encoder already received.
The gate is identical whatever the padded length, and the batch-order spread is 0.00 on all Table 6 checkpoints.
No new parameters.

**Old checkpoints:** a model trained before the fix should be evaluated with `--legacy_pad_pooling=1`.

### 2. All-padding clips

A clip where pose detection failed on every frame is all zeros, so the padding mask covered every position.
Attention then softmaxed over a row of `-inf` and the NaN spread through the batch, silently stopping training for the
mean-pooling variants. `collate` now keeps the first position of such a clip valid. This changes nothing on
WLASL, MSASL, ASL-Citizen or LSA64 (they have no such clip); it matters for the Peruvian data.

### 3. Length bucketing

`LengthBucketBatchSampler` groups clips of similar length so one long clip does not stretch a whole batch.
Padding drops from 68% to 16% (PUCP), 53% to 5% (WLASL100) and 48% to 2% (LSA64), so training is faster.
It is still random: the epoch is shuffled, sorted only inside pools of 50 batches, and batches are emitted in random order.
It changes speed and batch composition, not correctness (that comes from change 1).
The paper's PocketSign runs use `--bucket_by_length=1`; the retrained baselines do not.

### 4. Region-drop switch

**Before:** `--use_region_drop=0` removed the explicit region-drop step, but region drop was also one of the random spatial
transforms, so it still fired on about 25% of samples and erased the left hand 5 times more often than the right.
**Now** the flag removes it from both places. The spatial transforms are kept in a contiguous list so a missing one cannot
silently turn a random draw into a no-op.

### 5. Flip-only ablation

`--use_flip=0` removes the horizontal flip but puts an identity transform in its slot, so every other spatial transform
is drawn exactly as often as with flip on. Ignored when `--is_right_dominant=1` (which already disables flip, and is what
every paper run uses).

### 6. Static gate (control)

`--gate_mode=static` replaces the per-clip gate with one learned vector shared by all clips (like SiLT).
This is the control in Section 5.4.1: it keeps only 3.49 of the gate's 9.30 points on WLASL100. Default `mlp` is the paper's gate.

### 7. Selectable keypoint set

`--landmarks_ref` and `--connections_ref` choose the keypoint CSVs, so the pipeline can read another front end
(e.g. COCO-WholeBody-133) without touching the model (`hidden_dim` must be 2 x number of keypoints).
The arm-rotation augmentation now builds its joint chain only from joints the keypoint set has, and switches itself off
if a chain is too short. With the 96-keypoint files nothing changes.

### 8. `final_metrics.json`

`train.py` writes the final metrics of every run to `Results/checkpoints/<run>/.../final_metrics.json`, so results do not
depend on W&B (`--use_wandb=0` works). The paper's numbers are read from this file:
`test_loss_acc` / `test_loss_top5_acc` = test top-1 / top-5 at the paper's checkpoint rule
(minimum 80-epoch moving average of validation loss; this rule was already in the original code).

### 9. Temporal-direction metric

`permutate_metrics` now reports the similarity threshold 0.1 as well as 0.01. Not used in the PocketSign paper.

## Not in this repository

- **`--init_from`** (in the lab's `Pocket-sign` copy only): initialise from another corpus's checkpoint. It was for an
  in-language pretraining test and is not used in the paper.
- **Data and weights.** HDF5 files, checkpoints and ONNX models are not committed (see `.gitignore`).
  The new Peruvian studio recording and PUCP-132 will be released on acceptance.
- **Uni-Sign.** We do not copy Uni-Sign; `experiments/unisign/unisign_eed438b.patch` is our change to it (see below).

## Changes to Uni-Sign (for Table 3)

Patch against [Uni-Sign](https://github.com/ZechengLi19/Uni-Sign) commit `eed438b`, in `experiments/unisign/unisign_eed438b.patch`:

- `fine_tuning.py`
  - `POCKETSIGN_STOP_EPOCH=N` trains only the first N epochs of a longer schedule (the learning rate still follows the
    full schedule). The paper scores the first 200 epochs of a 2,000-epoch schedule.
  - Saves `rule_checkpoint.pth`, the checkpoint at **our** rule (minimum 80-epoch moving average of validation loss),
    so per-clip predictions can be compared with PocketSign.
  - Logs validation (`dev_*`) and test (`test_*`) metrics every epoch; saves only the last epoch's full checkpoint (1.2 GB each).
- `config.py`: the isolated-recognition (`WLASL`) dataset slot is pointed at our data through the environment variable
  `POCKETSIGN_UNISIGN_DATA`; `mt5_path` points at a local mT5-Base copy. **Edit both paths for your machine.**

"Own recipe" rows in Table 3 use Uni-Sign unmodified in behaviour: 20 epochs, cosine schedule, its own best-validation-accuracy checkpoint.
