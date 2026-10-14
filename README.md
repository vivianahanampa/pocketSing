# PocketSign

Code for **"PocketSign: Small Enough to Deploy, Strong Enough Without Pretraining"** (VISAPP 2027 submission).

PocketSign is a 0.61M-parameter, pose-only transformer for isolated sign language recognition, trained from scratch on
the target language. A **keypoint gate** weights each of its 192 input coordinates (96 keypoints x 2) per clip, before the encoder.

> In the code the model is called **`signert`** (`--model_name=signert`, `Src/signert/models/signert.py`).
> This repository is the lab's SignERT codebase plus the changes listed in **[CHANGES_FROM_SIGNERT.md](CHANGES_FROM_SIGNERT.md)**.

## Layout

```
train.py                     training and evaluation entry point
Src/datasets/                HDF5 dataset, augmentation, length-bucket sampler
Src/signert/models/          PocketSign (signert.py) and the baselines (others/: spoter, silt, gcn_bert, pose_tgcn, ...)
Src/signert/training/        training loop, metrics, all command-line flags (utils/parameters.py)
Data/                        96-keypoint definition (points_96.csv) and skeleton (connections_96.csv)
scripts/                     portable training scripts with the paper's settings
experiments/                 the exact scripts behind every table (lab-server paths); see experiments/README.md
Notebooks/                   augmentation demos (original SignERT)
```

## Install

```bash
pip install -r requirements.txt     # Python 3.9, PyTorch 2.2.1 + CUDA 12.1
```

## Data

Each corpus is three HDF5 files, `<prefix>-Train.hdf5`, `<prefix>-Val.hdf5`, `<prefix>-Test.hdf5`, holding RTMPose
whole-body keypoints reduced to the 96 points of `Data/points_96.csv` (42 face, 21 per hand, 12 upper body),
normalised by frame width and height. Data is not included in this repository.

| Corpus | prefix used in the paper | classes |
|---|---|---|
| WLASL100 | `WLASL100_96` | 100 |
| MSASL100 | `MSASL100_96` | 100 |
| ASL-Citizen100 | `ASLCitizen100_96` | 100 |
| LSA64 (signers 1-8 / 9 / 10) | `LSA64_96` | 64 |
| PUCP-132 | `combined132-96` | 132 |

## Train

```bash
# PocketSign, paper recipe (6,000 epochs max, early stopping 800, checkpoint at minimum 80-epoch moving average of val loss)
CUDA_VISIBLE_DEVICES=0 bash scripts/train_pocketsign.sh pucp132_s379 /path/to/hdf5 combined132-96 132 --seed=379

# A retrained baseline (spoter | silt | gcn_bert | pose_tgcn), same pipeline
CUDA_VISIBLE_DEVICES=0 bash scripts/train_baseline.sh pucp132_tgcn_s379 pose_tgcn /path/to/hdf5 combined132-96 132 --seed=379
```

Results go to `Results/checkpoints/<run>/.../final_metrics.json`. The paper reports
`test_loss_acc` (top-1) and `test_loss_top5_acc` (top-5): test accuracy at the checkpoint with the minimum 80-epoch moving
average of validation loss. Seeds in the paper: 379, 380, 381 (and 382 for LSA64).

Expected size: 615,076 parameters for 100 signs (608,128 for 64, 621,252 for 132).

## Reproducing the paper

`experiments/README.md` maps every table and figure to the script and run that produced it, including the Uni-Sign
fine-tuning (with our patch), the paired significance tests, the latency benchmarks (server, browser, laptop) and the
handedness analysis against ASL-LEX.

## License

Apache 2.0 (see `LICENSE`). Uni-Sign, ASL-LEX and the corpora have their own licences.
