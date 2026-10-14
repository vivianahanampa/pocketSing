#!/bin/bash
# Train PocketSign with the paper's Table 4 recipe (copied from run_v2_full.sh).
# usage: bash scripts/train_paper_recipe.sh <run_name> <gpu> <hdf5_dir> <prefix> <num_classes> <is_right_dominant> [extra train.py flags]
#   files expected: <hdf5_dir>/<prefix>-Train.hdf5, -Val.hdf5, -Test.hdf5
#   log: Results/logs/<run_name>.log ; checkpoints: Results/checkpoints/<run_name>/
set -u
cd "$(dirname "$0")/.."
PYTHON=/data/va0906/envs/signert_env/bin/python
name=$1 gpu=$2 dir=$3 prefix=$4 ncls=$5 ird=$6; shift 6
echo "[$(date '+%F %T')] start $name gpu=$gpu $dir/$prefix ncls=$ncls ird=$ird $*" | tee -a Results/logs/launcher.log
WANDB_API_KEY="" CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" train.py \
  --experiment_name="$name" --model_name=signert --use_wandb=0 --draw_points=0 --resume=0 \
  --training_set_path="$dir/${prefix}-Train.hdf5" --validation_set_path="$dir/${prefix}-Val.hdf5" --testing_set_path="$dir/${prefix}-Test.hdf5" \
  --num_classes="$ncls" --epochs=6000 --early_stopping_patience=800 \
  --hidden_dim=192 --num_heads=4 --num_layers_1=3 --dim_feedforward_encoder=64 \
  --lr=0.001 --weight_decay=0.001 --label_smoothing=0.2 --batch_size=64 --seed=379 \
  --optimizer=adamw --train_augmentation=1 --n_spatial_aug=3 --n_temporal_aug=3 \
  --use_mixup=1 --is_right_dominant="$ird" --bucket_by_length=1 "$@" > "Results/logs/${name}.log" 2>&1
echo "[$(date '+%F %T')] DONE $name (exit $?)" | tee -a Results/logs/launcher.log
