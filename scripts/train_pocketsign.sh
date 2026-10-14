#!/bin/bash
# Train PocketSign (code name: signert) with the paper's recipe.
# usage: bash scripts/train_pocketsign.sh <run_name> <hdf5_dir> <prefix> <num_classes> [extra train.py flags]
#   expects <hdf5_dir>/<prefix>-Train.hdf5, -Val.hdf5, -Test.hdf5 (96 keypoints per frame)
#   example: bash scripts/train_pocketsign.sh pucp132_s379 data/split combined132-96 132 --seed=379
#   GPU: set CUDA_VISIBLE_DEVICES. Python: set PYTHON (default: python).
# Recipe copied from experiments/training/train_paper_recipe.sh (the runs behind Tables 3 and 4).
set -u
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
name=$1 dir=$2 prefix=$3 ncls=$4; shift 4
mkdir -p Results/logs
WANDB_API_KEY="" "$PYTHON" train.py \
  --experiment_name="$name" --model_name=signert --use_wandb=0 --draw_points=0 --resume=0 \
  --training_set_path="$dir/${prefix}-Train.hdf5" --validation_set_path="$dir/${prefix}-Val.hdf5" --testing_set_path="$dir/${prefix}-Test.hdf5" \
  --num_classes="$ncls" --epochs=6000 --early_stopping_patience=800 \
  --hidden_dim=192 --num_heads=4 --num_layers_1=3 --dim_feedforward_encoder=64 \
  --lr=0.001 --weight_decay=0.001 --label_smoothing=0.2 --batch_size=64 --seed=379 \
  --optimizer=adamw --train_augmentation=1 --n_spatial_aug=3 --n_temporal_aug=3 \
  --use_mixup=1 --is_right_dominant=1 --bucket_by_length=1 "$@" 2>&1 | tee "Results/logs/${name}.log"
