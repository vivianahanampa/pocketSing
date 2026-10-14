#!/bin/bash
# Retrain a pretraining-free baseline (rows marked * in Table 4) in the same pipeline as PocketSign.
# usage: bash scripts/train_baseline.sh <run_name> <model> <hdf5_dir> <prefix> <num_classes> [extra train.py flags]
#   <model>: spoter | silt | gcn_bert | pose_tgcn
#   example: bash scripts/train_baseline.sh p132_pose_tgcn_s379 pose_tgcn data/split combined132-96 132 --seed=379
# Settings copied from experiments/training/run_fill_baselines.sh (same augmentation and checkpoint rule as PocketSign;
# no length bucketing, as in the paper's baseline runs). The transformer flags are ignored by the graph models.
set -u
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
name=$1 model=$2 dir=$3 prefix=$4 ncls=$5; shift 5
mkdir -p Results/logs
WANDB_API_KEY="" "$PYTHON" train.py \
  --experiment_name="$name" --model_name="$model" --use_wandb=0 --draw_points=0 --resume=0 \
  --training_set_path="$dir/${prefix}-Train.hdf5" --validation_set_path="$dir/${prefix}-Val.hdf5" --testing_set_path="$dir/${prefix}-Test.hdf5" \
  --num_classes="$ncls" --seed=379 --epochs=6000 --early_stopping_patience=800 \
  --hidden_dim=192 --num_heads=4 --num_layers_1=3 --num_layers_2=3 --dim_feedforward_encoder=64 --dim_feedforward_decoder=64 \
  --lr=0.001 --weight_decay=0.001 --label_smoothing=0.2 --batch_size=64 --optimizer=adamw \
  --train_augmentation=1 --n_spatial_aug=3 --n_temporal_aug=3 --use_mixup=1 --is_right_dominant=1 "$@" 2>&1 | tee "Results/logs/${name}.log"
